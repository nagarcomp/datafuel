"""
prefetch_loader.py — Tier 2: Prefetching (Latency Hiding)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

HPC Concept: Latency Hiding / Non-blocking Overlap
             While the GPU processes batch N, workers pre-load and
             pre-process batches N+1 … N+prefetch_factor into a buffer.
             This is the data-pipeline analogue of non-blocking MPI
             (Isend/Irecv): post the next transfer while computing
             the current result.

Curriculum link: HPC-2 Week 9 — Non-blocking MPI Isend/Irecv,
                 "overlap communication with computation"

Configuration:
  num_workers   = N_OPTIMAL (from Tier 1)
  prefetch_factor = 4       (4 batches pre-fetched into the buffer)
  pin_memory    = False     (isolated; added in Tier 3)
  cache         = None
  storage format= JPEG
"""

import sys
import os

import torch
from torch.utils.data import DataLoader
from torchvision import datasets

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    DATA_DIR, BATCH_SIZE, SEED, DEVICE,
    N_OPTIMAL_WORKERS, PREFETCH_FACTOR,
)
from src.utils import (
    seed_everything, get_model, get_transforms,
    measure_throughput, save_results_json,
)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def build_loader(
    num_workers: int     = N_OPTIMAL_WORKERS,
    prefetch_factor: int = PREFETCH_FACTOR,
) -> DataLoader:
    """
    DataLoader with prefetching enabled.

    prefetch_factor=k means each worker pre-loads k batches ahead of
    the consumer (training loop), hiding I/O latency behind compute.
    Requires num_workers >= 1 (prefetch_factor is ignored otherwise).
    """
    if num_workers == 0:
        # prefetch_factor is incompatible with num_workers=0
        prefetch_factor = None

    transform = get_transforms(train=True)
    dataset   = datasets.CIFAR100(
        root=DATA_DIR, train=True, download=True, transform=transform
    )

    kwargs = dict(
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=(num_workers > 0),
    )
    if num_workers > 0 and prefetch_factor is not None:
        kwargs["prefetch_factor"] = prefetch_factor

    return DataLoader(dataset, **kwargs)


def run(n_batches: int = 100, baseline_throughput: float = None) -> dict:
    """
    Benchmark Tier-2: measure latency-hiding gain from prefetching.

    Args:
        n_batches          : number of batches to time
        baseline_throughput: Tier-0 throughput for speedup calculation
    """
    seed_everything(SEED)
    print("\n" + "═"*60)
    print(f"  TIER 2 — Prefetching (prefetch_factor={PREFETCH_FACTOR}, "
          f"workers={N_OPTIMAL_WORKERS})")
    print("═"*60)

    loader  = build_loader()
    model   = get_model(DEVICE)
    metrics = measure_throughput(loader, model, n_batches=n_batches)

    metrics["tier"]           = "Tier 2 — Prefetch"
    metrics["num_workers"]    = N_OPTIMAL_WORKERS
    metrics["prefetch_factor"]= PREFETCH_FACTOR
    metrics["pin_memory"]     = False
    metrics["cache"]          = False
    metrics["format"]         = "JPEG (PIL)"

    if baseline_throughput:
        metrics["speedup"] = round(metrics["throughput"] / baseline_throughput, 3)

    _print_latency_analysis(metrics)
    save_results_json(metrics, "tier2_prefetch")
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Analysis helpers
# ─────────────────────────────────────────────────────────────────────────────

def _print_latency_analysis(metrics: dict) -> None:
    """Explain the latency-hiding effect using measured timing."""
    load_ms = metrics["avg_load_ms"]
    fwd_ms  = metrics["avg_fwd_ms"]
    total   = load_ms + fwd_ms if (load_ms + fwd_ms) > 0 else 1
    overlap = max(0, min(load_ms, fwd_ms))
    hidden  = 100 * overlap / total

    print(f"\n  ┌─ Tier 2 Results ─────────────────────────────────")
    print(f"  │  Throughput      : {metrics['throughput']:>10,.1f} img/s")
    print(f"  │  Epoch time      : {metrics['epoch_time']:>10.2f} s")
    print(f"  │  Avg load/batch  : {load_ms:>10.2f} ms")
    print(f"  │  Avg fwd/batch   : {fwd_ms:>10.2f} ms")
    print(f"  │  Est. overlap    : {hidden:>9.1f}%  (latency hidden)")
    if "speedup" in metrics:
        print(f"  │  Speedup over T0 : {metrics['speedup']:>10.2f}x")
    print(f"  └───────────────────────────────────────────────────")
    print(f"\n  HPC note: prefetch_factor={metrics['prefetch_factor']} → workers pre-load")
    print(f"            {metrics['prefetch_factor']} batches ahead, like MPI Isend/Irecv posting")
    print(f"            next transfer while current is being processed.")


# ─────────────────────────────────────────────────────────────────────────────
# Standalone entry-point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    metrics = run(n_batches=100)
