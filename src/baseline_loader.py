"""
baseline_loader.py — Tier 0: Sequential DataLoader (no optimisation)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

HPC Concept: Establishes ground truth for the data bottleneck.
             Proves that ~70% of epoch wall-time is spent in data
             loading, not in GPU compute — the core problem statement.

Configuration:
  num_workers   = 0   (single-threaded; Python GIL fully active)
  pin_memory    = False
  prefetch      = None
  cache         = None
  storage format= JPEG via torchvision CIFAR100 (PIL decode on every sample)

Profiling method:
  torch.profiler → Chrome trace JSON (open in chrome://tracing)
  cProfile       → cumulative call stats printed to stdout
"""

import sys
import os
import time
import cProfile
import pstats
import io

import torch
from torch.profiler import profile, record_function, ProfilerActivity
from torch.utils.data import DataLoader
from torchvision import datasets

# Allow running as __main__ or imported from benchmark/run_all.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    DATA_DIR, BATCH_SIZE, SEED,
    DEVICE, TRACE_BASELINE, RESULTS_DIR,
)
from src.utils import (
    seed_everything, get_model, get_transforms,
    measure_throughput, SystemMonitor, save_results_json,
)


# ─────────────────────────────────────────────────────────────────────────────
# Public API (called by benchmark/run_all.py)
# ─────────────────────────────────────────────────────────────────────────────

def build_loader() -> DataLoader:
    """Return the Tier-0 DataLoader (sequential, no optimisation)."""
    transform = get_transforms(train=True)
    dataset   = datasets.CIFAR100(
        root=DATA_DIR, train=True, download=True, transform=transform
    )
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,       # ← KEY: single-threaded
        pin_memory=False,    # ← KEY: pageable memory
    )


def run(n_batches: int = 100, run_profiler: bool = True) -> dict:
    """
    Execute Tier-0 benchmark.

    Returns metrics dict compatible with benchmark/run_all.py aggregator.
    """
    seed_everything(SEED)
    print("\n" + "═"*60)
    print("  TIER 0 — Baseline (Sequential DataLoader, num_workers=0)")
    print("═"*60)

    loader = build_loader()
    model  = get_model(DEVICE)

    # ── System monitor (background thread) ────────────────────────────────
    monitor = SystemMonitor(interval=0.5).start()

    # ── Core throughput measurement ───────────────────────────────────────
    metrics = measure_throughput(loader, model, n_batches=n_batches)

    sys_stats = monitor.stop()

    # Annotate metrics
    metrics["tier"]        = "Tier 0 — Baseline"
    metrics["num_workers"] = 0
    metrics["pin_memory"]  = False
    metrics["prefetch"]    = None
    metrics["cache"]       = False
    metrics["format"]      = "JPEG (PIL)"
    metrics["system"]      = sys_stats

    # ── torch.profiler: prove the bottleneck ─────────────────────────────
    if run_profiler:
        _run_torch_profiler(loader, model)

    # ── cProfile: top functions by cumulative time ────────────────────────
    if run_profiler:
        _run_cprofile(loader)

    # Print summary
    print(f"\n  ┌─ Tier 0 Results ─────────────────────────────────")
    print(f"  │  Throughput  : {metrics['throughput']:>10,.1f} img/s")
    print(f"  │  Epoch time  : {metrics['epoch_time']:>10.2f} s  ({n_batches} batches)")
    print(f"  │  Avg load    : {metrics['avg_load_ms']:>10.2f} ms/batch")
    print(f"  │  Avg forward : {metrics['avg_fwd_ms']:>10.2f} ms/batch")
    print(f"  └───────────────────────────────────────────────────")

    save_results_json(metrics, "tier0_baseline")
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Profiling helpers
# ─────────────────────────────────────────────────────────────────────────────

def _run_torch_profiler(loader: DataLoader, model: torch.nn.Module) -> None:
    """
    Run torch.profiler to capture a CPU timeline showing the split
    between data_loading and forward_pass activities.

    The trace is saved as JSON and can be opened at chrome://tracing.
    """
    print("\n  [profiler] Running torch.profiler (30 batches) ...")
    os.makedirs(os.path.dirname(TRACE_BASELINE), exist_ok=True)

    activities = [ProfilerActivity.CPU]
    if DEVICE == "cuda":
        activities.append(ProfilerActivity.CUDA)

    with profile(
        activities=activities,
        record_shapes=True,
        with_stack=True,
        profile_memory=True,
    ) as prof:
        for i, (data, target) in enumerate(loader):
            with record_function("data_loading"):
                data, target = data.to(DEVICE), target.to(DEVICE)
            with record_function("forward_pass"):
                _ = model(data)
            if i >= 30:
                break

    # Print top-10 operations by self CPU time
    table = prof.key_averages().table(
        sort_by="self_cpu_time_total", row_limit=10
    )
    print("\n  ── torch.profiler: Top-10 ops by self CPU time ──────────")
    for line in table.split("\n"):
        print(f"  {line}")

    # Export Chrome trace
    prof.export_chrome_trace(TRACE_BASELINE)
    print(f"\n  ✓  Chrome trace → {TRACE_BASELINE}")
    print(     "     Open at:  chrome://tracing  (load the JSON file)")

    # Compute data-loading share
    key_avgs = prof.key_averages()
    total_cpu = sum(k.self_cpu_time_total for k in key_avgs)
    data_cpu  = sum(k.self_cpu_time_total for k in key_avgs
                    if "data_loading" in k.key or "DataLoader" in k.key
                    or "PIL" in k.key or "imread" in k.key
                    or "_worker" in k.key)

    if total_cpu > 0:
        pct = 100.0 * data_cpu / total_cpu
        print(f"\n  ★  Data loading share of total CPU time: {pct:.1f}%")
        print(     "     (Proposal target: ~70% → proves bottleneck)")


def _run_cprofile(loader: DataLoader, n_batches: int = 20) -> None:
    """
    Run cProfile over n_batches of data loading.
    Prints top-15 functions by cumulative time.
    """
    print("\n  [profiler] Running cProfile ...")

    pr = cProfile.Profile()
    pr.enable()
    for i, (_, _) in enumerate(loader):
        if i >= n_batches:
            break
    pr.disable()

    buf = io.StringIO()
    ps  = pstats.Stats(pr, stream=buf).sort_stats("cumulative")
    ps.print_stats(15)

    print("\n  ── cProfile: Top-15 by cumulative time ───────────────────")
    for line in buf.getvalue().split("\n")[:30]:
        print(f"  {line}")

    # Save cProfile output
    profile_path = os.path.join(RESULTS_DIR, "cprofile_baseline.txt")
    with open(profile_path, "w") as f:
        ps2 = pstats.Stats(pr, stream=f).sort_stats("cumulative")
        ps2.print_stats(30)
    print(f"\n  ✓  cProfile stats → {profile_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Standalone entry-point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    metrics = run(n_batches=100, run_profiler=True)
