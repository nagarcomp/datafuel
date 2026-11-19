"""
parallel_loader.py — Tier 1: Multi-Worker Parallel DataLoader
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

HPC Concept: Fork-Join Parallelism / OpenMP analogy
             Each worker is a forked process (fork() on POSIX) that
             reads and decodes images independently, then joins results
             into the main-process batch queue.

Curriculum link: HPC-1 Week 4 — OpenMP, Amdahl's Law
                 Efficiency = Speedup / N_workers → decreases after
                 N_workers > physical_cores / 2 (hyper-threading overhead).

Experiment:
  Sweep num_workers ∈ {0, 2, 4, 8} (or up to physical core count).
  Record throughput (img/s) and epoch wall-time for each setting.
  Plot both graphs to visualise Amdahl's Law curve.

Configuration matrix:
  pin_memory    = False  (isolated variable — not yet optimised)
  prefetch      = default
  cache         = None
  storage format= JPEG
"""

import sys
import os
import time

import torch
from torch.utils.data import DataLoader
from torchvision import datasets

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    DATA_DIR, BATCH_SIZE, SEED, DEVICE,
    WORKER_SWEEP, N_OPTIMAL_WORKERS,
)
from src.utils import (
    seed_everything, get_model, get_transforms,
    measure_throughput, save_results_json,
)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def build_loader(num_workers: int) -> DataLoader:
    """
    Build a DataLoader with the specified number of worker processes.

    persistent_workers=True avoids the Python process spawn overhead
    on every iteration after the first (significant on Windows/macOS).
    """
    transform = get_transforms(train=True)
    dataset   = datasets.CIFAR100(
        root=DATA_DIR, train=True, download=True, transform=transform
    )
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=(num_workers > 0),
    )


def run(n_batches: int = 100) -> dict:
    """
    Sweep num_workers values and measure throughput for each.

    Returns a dict keyed by num_workers with per-worker metrics.
    Also identifies the optimal worker count for downstream tiers.
    """
    seed_everything(SEED)
    print("\n" + "═"*60)
    print("  TIER 1 — Parallel DataLoader (num_workers sweep)")
    print("═"*60)

    model   = get_model(DEVICE)
    results = {}
    baseline_tp = None

    for n_workers in WORKER_SWEEP:
        print(f"\n  ── Testing num_workers = {n_workers} ──────────────────────")
        loader  = build_loader(n_workers)
        metrics = measure_throughput(loader, model, n_batches=n_batches)

        if baseline_tp is None:
            baseline_tp = metrics["throughput"] if metrics["throughput"] > 0 else 1

        # Amdahl's Law derived metrics
        speedup    = metrics["throughput"] / baseline_tp
        efficiency = speedup / max(n_workers, 1)

        metrics["tier"]        = f"Tier 1 — Workers={n_workers}"
        metrics["num_workers"] = n_workers
        metrics["pin_memory"]  = False
        metrics["prefetch"]    = None
        metrics["cache"]       = False
        metrics["format"]      = "JPEG (PIL)"
        metrics["speedup"]     = round(speedup, 3)
        metrics["efficiency"]  = round(efficiency, 3)

        results[n_workers] = metrics

        print(f"  ✓  {n_workers:2d} workers | "
              f"{metrics['throughput']:>8,.1f} img/s | "
              f"speedup={speedup:.2f}x | "
              f"efficiency={efficiency:.2f}")

    # Identify optimal worker count
    best_n = max(results, key=lambda k: results[k]["throughput"])

    summary = {
        "tier":           "Tier 1 — Multi-Worker",
        "worker_results": results,
        "optimal_workers": best_n,
        "best_throughput": results[best_n]["throughput"],
        "baseline_throughput": baseline_tp,
    }

    print(f"\n  ★  Optimal num_workers = {best_n} "
          f"({results[best_n]['throughput']:,.1f} img/s)")
    print(f"     Speedup over baseline: {results[best_n]['speedup']:.2f}x")

    _print_amdahl_analysis(results)
    save_results_json(summary, "tier1_parallel")
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Analysis helpers
# ─────────────────────────────────────────────────────────────────────────────

def _print_amdahl_analysis(results: dict) -> None:
    """Print Amdahl's Law parallel efficiency table."""
    print("\n  ── Amdahl's Law Parallel Efficiency ────────────────────")
    print(f"  {'Workers':>8} {'img/s':>10} {'Speedup':>9} {'Efficiency':>12}")
    print("  " + "─"*45)
    baseline_tp = results[min(results.keys())]["throughput"] or 1

    for n, m in sorted(results.items()):
        sp  = m["throughput"] / baseline_tp
        eff = sp / max(n, 1)
        bar = "█" * int(eff * 10)
        print(f"  {n:>8}  {m['throughput']:>10,.1f}  {sp:>9.2f}x  {eff:>10.2f}  {bar}")

    print()
    print("  Note: Efficiency < 1.0 indicates overhead (IPC, fork, GIL).")
    print("        Efficiency drops after num_workers > physical_cores / 2.")


# ─────────────────────────────────────────────────────────────────────────────
# Standalone entry-point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    summary = run(n_batches=100)
