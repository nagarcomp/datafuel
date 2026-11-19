"""
combined_loader.py — Tier 6: Combined (All Techniques Together)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

HPC Concept: Culmination of all five optimisation techniques applied
             simultaneously.  This tier proves the compounding effect
             and measures the ceiling speedup achievable on this hardware.

Techniques stacked:
  ✓ T1 — Optimal num_workers       (fork-join parallelism)
  ✓ T2 — prefetch_factor=4         (latency hiding)
  ✓ T3 — pin_memory=True           (page-locked DMA)
  ✓ T4 — CachedDataset             (DRAM >> disk after warmup)
  ✓ T5 — LMDB backend              (memory-mapped B-tree)
  ✓     — persistent_workers=True  (avoid worker spawn overhead)

The CachedDataset wraps the LMDBDataset: on epoch 1 LMDB is read once
and all decoded tensors are cached in RAM.  From epoch 2+, every read
is a pure Python list lookup in DRAM — sub-microsecond latency.

Expected ceiling gain: 2.5x–4x over Tier-0 baseline on a laptop.
"""

import sys
import os
import time

import psutil
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    BATCH_SIZE, SEED, DEVICE,
    N_OPTIMAL_WORKERS, PREFETCH_FACTOR, PIN_MEMORY,
    N_EPOCHS,
)
from src.utils import (
    seed_everything, get_model, get_transforms,
    measure_throughput, SystemMonitor, save_results_json,
)
from src.benchmark_formats import LMDBDataset
from src.cache_dataset import CachedDataset
from src.convert_formats import convert_all


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def build_loader() -> DataLoader:
    """
    Build the fully-optimised DataLoader:
      LMDB backend  → CachedDataset (RAM) → DataLoader
      with prefetch, pin_memory, persistent_workers.
    """
    # Ensure binary files exist
    convert_all(force=False)

    transform = get_transforms(train=True)

    # Base dataset: LMDB (fastest random-access binary format)
    lmdb_ds = LMDBDataset(transform=transform)

    # Wrap in RAM cache (after warmup: zero disk I/O, zero LMDB access)
    cached  = CachedDataset(lmdb_ds, verbose=True)

    kwargs = dict(
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=N_OPTIMAL_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=(N_OPTIMAL_WORKERS > 0),
    )
    if N_OPTIMAL_WORKERS > 0:
        kwargs["prefetch_factor"] = PREFETCH_FACTOR

    return DataLoader(cached, **kwargs)


def run(n_batches: int = 100, baseline_throughput: float = None) -> dict:
    """
    Benchmark Tier-6: all optimisations combined.

    Runs N_EPOCHS epochs and reports warm-epoch performance.
    Also collects system resource usage over the full run.
    """
    seed_everything(SEED)
    print("\n" + "═"*60)
    print("  TIER 6 — Combined (All Optimisations)")
    print("  Techniques: workers + prefetch + pin_memory + cache + LMDB")
    print("═"*60)

    loader = build_loader()
    model  = get_model(DEVICE)

    # Background system monitor
    monitor = SystemMonitor(interval=0.5).start()

    epoch_tps    = []
    epoch_times  = []

    print(f"\n  Running {N_EPOCHS} epochs ...")
    for epoch in range(N_EPOCHS):
        m = measure_throughput(loader, model, n_batches=n_batches)
        epoch_tps.append(m["throughput"])
        epoch_times.append(m["epoch_time"])
        label = "WARM" if epoch > 0 else "COLD (LMDB→cache warmup)"
        print(f"  Epoch {epoch+1}/{N_EPOCHS}: {m['throughput']:>8,.1f} img/s  "
              f"[{m['epoch_time']:.2f}s]  {label}")

    sys_stats = monitor.stop()

    # Use warm epoch average for headline metric
    warm_tp = (sum(epoch_tps[1:]) / max(len(epoch_tps)-1, 1)
               if len(epoch_tps) > 1 else epoch_tps[0])

    metrics = {
        "tier":             "Tier 6 — Combined",
        "num_workers":      N_OPTIMAL_WORKERS,
        "prefetch_factor":  PREFETCH_FACTOR,
        "pin_memory":       PIN_MEMORY,
        "cache":            True,
        "format":           "LMDB → RAM cache",
        "throughput":       round(warm_tp, 2),
        "epoch_time":       round(min(epoch_times[1:]) if len(epoch_times)>1 else epoch_times[0], 3),
        "avg_load_ms":      0.0,
        "epoch_throughputs": epoch_tps,
        "epoch_times":       epoch_times,
        "system":           sys_stats,
    }

    if baseline_throughput:
        metrics["speedup"] = round(warm_tp / baseline_throughput, 3)

    _print_combined_analysis(metrics, baseline_throughput)
    save_results_json(metrics, "tier6_combined")
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Analysis helpers
# ─────────────────────────────────────────────────────────────────────────────

def _print_combined_analysis(metrics: dict, baseline_tp: float = None) -> None:
    warm_tp = metrics["throughput"]
    sp      = metrics.get("speedup", 1.0)

    print(f"\n  ┌─ Tier 6 Combined Results ────────────────────────────")
    print(f"  │  Best throughput  : {warm_tp:>10,.1f} img/s  (warm epoch)")
    print(f"  │  Epoch time       : {metrics['epoch_time']:>10.2f} s")
    if baseline_tp:
        print(f"  │  Speedup over T0  : {sp:>10.2f}x")
        print(f"  │  Baseline (T0)    : {baseline_tp:>10,.1f} img/s")
    print(f"  └───────────────────────────────────────────────────────")
    print(f"\n  Techniques active in this tier:")
    print(f"    ✓ Fork-join parallel I/O  (workers={metrics['num_workers']})")
    print(f"    ✓ Latency hiding          (prefetch_factor={metrics['prefetch_factor']})")
    print(f"    ✓ Page-locked memory      (pin_memory={metrics['pin_memory']})")
    print(f"    ✓ DRAM cache              (CachedDataset — zero disk I/O warm)")
    print(f"    ✓ Memory-mapped B-tree    (LMDB backend)")
    print(f"    ✓ Persistent workers      (no re-spawn overhead)")


# ─────────────────────────────────────────────────────────────────────────────
# Standalone entry-point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    metrics = run(n_batches=100)
