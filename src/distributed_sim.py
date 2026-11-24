"""
distributed_sim.py — Simulated Data-Parallel All-Reduce Step-Time Breakdown
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

HPC-3 Reference  (Pages 36–55 — "Data-Parallel Distributed Training"):

  "Step Time = Compute Time + Communication Time (All-Reduce) + I/O Time + Overhead"
  — HPC-3, Page 51 (Step-Time Equation)

  "Phase 3: Gradient Aggregation (All-Reduce Collective)
   All GPUs participate in an MPI-style all-reduce operation (or equivalent).
   Each GPU sends its local gradients; receives the sum (or average).
   This is the bottleneck; can dominate runtime for small models or large clusters."
  — HPC-3, Pages 46–47

  "I/O bottlenecks: Data loading and preprocessing can't keep up with
   accelerators; GPUs sit idle."
  — HPC-3, Page 40 (Scaling Efficiency — Factors that hurt)

Key insight this module demonstrates:
  An unoptimised data pipeline (Tier 0) WASTES the All-Reduce advantage:
    → GPU idles waiting for data, not for gradients
    → Adding more GPUs cannot fix an I/O bottleneck
  After optimisation (Tier 6), the data pipeline is fast enough that:
    → Gradient communication becomes the next bottleneck (expected HPC-3 outcome)
    → The system is correctly bottlenecked at compute/communication, not I/O

Simulation approach (no real cluster needed):
  - Runs the standard forward + backward pass locally
  - Simulates the All-Reduce gradient sync using torch.sum() over a tensor
    whose size matches the model's total gradient bytes (realistic cost proxy)
  - Reports: load% | fwd% | bwd% | sync% per tier
"""

import sys
import os
import time
from typing import Dict, Any, Optional, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import DEVICE, BATCH_SIZE, BENCHMARK_BATCHES, WARMUP_BATCHES, SEED
from src.utils import seed_everything, get_model


# ─────────────────────────────────────────────────────────────────────────────
# All-Reduce simulation
# ─────────────────────────────────────────────────────────────────────────────

def _simulate_allreduce_cost(model: nn.Module, n_workers: int = 4,
                              device: str = DEVICE) -> float:
    """
    Simulate the wall-clock time for one All-Reduce gradient sync.

    HPC-3 (Page 630):
      "Ring All-Reduce: total data transmitted = 2n × message_size"
      "Latency: requires 2(n-1) steps"

    We simulate this by aggregating all gradient tensors into a flat
    buffer and performing a sum reduction — a realistic proxy for the
    CPU-side cost of gradient synchronisation on a single machine.

    Args:
        model     : Model whose gradient tensors define message size
        n_workers : Number of simulated parallel workers (ranks)
        device    : Computation device

    Returns:
        Elapsed time in seconds for the simulated All-Reduce
    """
    # Collect all gradient-eligible parameter tensors
    grad_tensors = [p.data.clone() for p in model.parameters() if p.requires_grad]

    if not grad_tensors:
        # If backbone is frozen, use a proxy tensor sized like a typical grad buffer
        total_params = sum(p.numel() for p in model.parameters())
        grad_tensors = [torch.zeros(total_params // 10, device=device)]

    # Simulate ring All-Reduce: 2(n-1) passes over the gradient data
    # We time n_workers iterations of sum-reduction as a proxy
    t0 = time.perf_counter()
    for _ in range(2 * max(n_workers - 1, 1)):
        for g in grad_tensors:
            _ = g.sum()           # simulates gradient aggregation kernel
    if device == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    return t1 - t0


# ─────────────────────────────────────────────────────────────────────────────
# Per-step breakdown measurement
# ─────────────────────────────────────────────────────────────────────────────

def measure_step_breakdown(
    loader: DataLoader,
    model: nn.Module,
    n_batches: int = BENCHMARK_BATCHES,
    warmup: int = WARMUP_BATCHES,
    n_simulated_workers: int = 4,
    device: str = DEVICE,
) -> Dict[str, Any]:
    """
    Measure per-step time breakdown: load | fwd | bwd | sync.

    HPC-3 Step-Time Equation (Page 51):
      Step Time = I/O Time + Compute Time (fwd+bwd) + Communication (sync) + Overhead

    Args:
        loader               : DataLoader for the tier being measured
        model                : Model (should be trainable for backward pass)
        n_batches            : Number of timed steps
        warmup               : Warmup steps (discarded)
        n_simulated_workers  : Simulated MPI ranks for All-Reduce cost
        device               : Computation device

    Returns dict with time budgets and step-time equation components.
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.01, momentum=0.9
    )

    load_times: List[float] = []
    fwd_times:  List[float] = []
    bwd_times:  List[float] = []
    sync_times: List[float] = []

    model.train()
    it = iter(loader)

    # Warmup
    for _ in range(warmup):
        try:
            data, target = next(it)
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(data), target)
            loss.backward()
            optimizer.step()
        except StopIteration:
            it = iter(loader)

    # Timed steps
    t_wall_start = time.perf_counter()
    for _ in range(n_batches):
        try:
            # Phase 1: Data Loading (I/O Time)
            t0 = time.perf_counter()
            data, target = next(it)
            data, target = data.to(device), target.to(device)
            t1 = time.perf_counter()

            # Phase 2: Forward Pass
            optimizer.zero_grad(set_to_none=True)
            outputs = model(data)
            loss = criterion(outputs, target)
            t2 = time.perf_counter()

            # Phase 3: Backward Pass (gradient computation)
            loss.backward()
            t3 = time.perf_counter()

            # Phase 4: Simulated All-Reduce gradient sync (HPC-3 communication)
            sync_s = _simulate_allreduce_cost(model, n_simulated_workers, device)
            t4 = time.perf_counter()

            # Phase 5: Parameter update (included in overhead)
            optimizer.step()

            load_times.append(t1 - t0)
            fwd_times.append(t2 - t1)
            bwd_times.append(t3 - t2)
            sync_times.append(sync_s)

        except StopIteration:
            it = iter(loader)

    t_wall = time.perf_counter() - t_wall_start
    model.eval()

    total_load = sum(load_times)
    total_fwd  = sum(fwd_times)
    total_bwd  = sum(bwd_times)
    total_sync = sum(sync_times)
    total_other = max(t_wall - total_load - total_fwd - total_bwd - total_sync, 0.0)

    step_time_ms = t_wall / n_batches * 1000

    def pct(x):
        return round(100 * x / t_wall, 2) if t_wall > 0 else 0.0

    return {
        "step_time_ms":     round(step_time_ms, 3),
        "total_wall_s":     round(t_wall, 3),
        "n_batches":        n_batches,
        "n_simulated_workers": n_simulated_workers,
        # Absolute times
        "load_s":           round(total_load, 4),
        "fwd_s":            round(total_fwd, 4),
        "bwd_s":            round(total_bwd, 4),
        "sync_s":           round(total_sync, 4),
        "other_s":          round(total_other, 4),
        # Percentages (Step-Time Equation breakdown)
        "load_pct":         pct(total_load),
        "fwd_pct":          pct(total_fwd),
        "bwd_pct":          pct(total_bwd),
        "sync_pct":         pct(total_sync),
        "other_pct":        pct(total_other),
        # Avg per step
        "avg_load_ms":      round(total_load / n_batches * 1000, 3),
        "avg_fwd_ms":       round(total_fwd  / n_batches * 1000, 3),
        "avg_bwd_ms":       round(total_bwd  / n_batches * 1000, 3),
        "avg_sync_ms":      round(total_sync / n_batches * 1000, 3),
    }


def run_step_breakdown_sweep(
    tier_loaders: Dict[str, DataLoader],
    n_batches: int = 50,
    n_simulated_workers: int = 4,
    device: str = DEVICE,
) -> Dict[str, Dict]:
    """
    Run step-time breakdown analysis across all tier loaders.

    Uses a fresh model per sweep (not shared) to allow backward pass.

    Args:
        tier_loaders         : {"Tier 0 — Baseline": loader, ...}
        n_batches            : Steps per tier (keep ≤ 50 for speed)
        n_simulated_workers  : Simulated MPI ranks (default 4)
        device               : Computation device

    Returns dict of tier_label → step_breakdown_metrics
    """
    seed_everything(SEED)
    model = get_model(device)

    # Unfreeze backbone for backward pass (needed to simulate gradient sync)
    for p in model.parameters():
        p.requires_grad_(True)

    print("\n" + "═" * 70)
    print("  STEP-TIME BREAKDOWN: I/O | Fwd | Bwd | All-Reduce Sync")
    print("  HPC-3 Reference: Pages 36–55 (Data-Parallel Distributed Training)")
    print(f"  Simulated MPI workers: {n_simulated_workers}")
    print("═" * 70)
    print(f"  {'Tier':<28} {'Step(ms)':>9} {'Load%':>7} {'Fwd%':>7} "
          f"{'Bwd%':>7} {'Sync%':>7} {'Other%':>7}")
    print("  " + "─" * 70)

    results = {}
    for label, loader in tier_loaders.items():
        m = measure_step_breakdown(
            loader, model,
            n_batches=n_batches,
            n_simulated_workers=n_simulated_workers,
            device=device,
        )
        results[label] = m
        bottleneck = ""
        if m["load_pct"] > 40:
            bottleneck = "← I/O BOTTLENECK"
        elif m["sync_pct"] > 30:
            bottleneck = "← COMM BOTTLENECK"
        elif m["fwd_pct"] + m["bwd_pct"] > 50:
            bottleneck = "← COMPUTE BOUND"

        print(f"  {label:<28} {m['step_time_ms']:>8.1f}  "
              f"{m['load_pct']:>6.1f}% {m['fwd_pct']:>6.1f}% "
              f"{m['bwd_pct']:>6.1f}% {m['sync_pct']:>6.1f}% "
              f"{m['other_pct']:>6.1f}%  {bottleneck}")

    print()
    print("  HPC-3 Key Insight (Step-Time Equation, Page 51):")
    print("    Step Time = I/O Time + Compute Time + All-Reduce Sync + Overhead")
    print("    Tier 0: Large Load% → I/O bottleneck → Adding GPUs cannot help!")
    print("    Tier 6: Small Load% → Compute+Sync dominate → Distributed training scales.")
    print()

    return results
