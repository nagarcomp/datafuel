"""
pinned_loader.py — Tier 3: Pinned (Page-Locked) Memory
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

HPC Concept: Page-locked (pinned) host memory for zero-copy DMA.
             Normal (pageable) memory must be staged through a pinned
             buffer before DMA to the device.  Pinned allocation lets
             the DMA engine read directly from the host buffer, cutting
             CPU→GPU transfer time by 20-40% (GPU workloads).

Curriculum link: HPC-1 Week 1-2 — Memory Hierarchy, transfer speeds
                 PCIe DMA bandwidth: pageable ~8 GB/s, pinned ~12 GB/s
                 (typical values; Nsight Systems timeline shows the gap)

CPU-only note: pin_memory=True still reduces DataLoader overhead by
               letting the kernel avoid an extra copy from pageable to
               pinned staging buffer before tensor construction.
               Benefit is 5-15% on CPU-only; much larger with a GPU.

Configuration:
  num_workers   = N_OPTIMAL
  prefetch_factor = PREFETCH_FACTOR
  pin_memory    = True         ← this tier's addition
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
    N_OPTIMAL_WORKERS, PREFETCH_FACTOR, PIN_MEMORY,
)
from src.utils import (
    seed_everything, get_model, get_transforms,
    measure_throughput, save_results_json,
)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def build_loader() -> DataLoader:
    """
    DataLoader with pin_memory=True.

    pin_memory allocates host tensors in page-locked memory so the CUDA
    DMA engine can transfer them without an intermediate copy.
    On CPU-only systems it still avoids one internal memcpy.
    """
    transform = get_transforms(train=True)
    dataset   = datasets.CIFAR100(
        root=DATA_DIR, train=True, download=True, transform=transform
    )

    kwargs = dict(
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=N_OPTIMAL_WORKERS,
        pin_memory=PIN_MEMORY,       # ← KEY change vs Tier 2
        persistent_workers=(N_OPTIMAL_WORKERS > 0),
    )
    if N_OPTIMAL_WORKERS > 0:
        kwargs["prefetch_factor"] = PREFETCH_FACTOR

    return DataLoader(dataset, **kwargs)


def run(n_batches: int = 100, baseline_throughput: float = None) -> dict:
    """Benchmark Tier-3: quantify page-locked memory benefit."""
    seed_everything(SEED)
    print("\n" + "═"*60)
    print(f"  TIER 3 — Pinned Memory (pin_memory={PIN_MEMORY})")
    print("═"*60)

    loader  = build_loader()
    model   = get_model(DEVICE)
    metrics = measure_throughput(loader, model, n_batches=n_batches)

    metrics["tier"]            = "Tier 3 — Pinned Memory"
    metrics["num_workers"]     = N_OPTIMAL_WORKERS
    metrics["prefetch_factor"] = PREFETCH_FACTOR
    metrics["pin_memory"]      = PIN_MEMORY
    metrics["cache"]           = False
    metrics["format"]          = "JPEG (PIL)"

    if baseline_throughput:
        metrics["speedup"] = round(metrics["throughput"] / baseline_throughput, 3)

    _print_pin_analysis(metrics)
    save_results_json(metrics, "tier3_pinned")
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Analysis helpers
# ─────────────────────────────────────────────────────────────────────────────

def _print_pin_analysis(metrics: dict) -> None:
    pin_active = metrics.get("pin_memory", False)
    device_note = (
        "  GPU detected: pin_memory gives full DMA zero-copy benefit (20-40%)."
        if DEVICE == "cuda"
        else "  CPU-only: pin_memory avoids internal staging copy (5-15% gain)."
    )

    print(f"\n  ┌─ Tier 3 Results ─────────────────────────────────")
    print(f"  │  Throughput      : {metrics['throughput']:>10,.1f} img/s")
    print(f"  │  Epoch time      : {metrics['epoch_time']:>10.2f} s")
    print(f"  │  Avg load/batch  : {metrics['avg_load_ms']:>10.2f} ms")
    print(f"  │  pin_memory      : {str(pin_active):>10}")
    if "speedup" in metrics:
        print(f"  │  Speedup over T0 : {metrics['speedup']:>10.2f}x")
    print(f"  └───────────────────────────────────────────────────")
    print(f"\n  {device_note}")
    print(f"  Memory hierarchy: Pinned DRAM → PCIe DMA → GPU VRAM")
    print(f"  vs Pageable: CPU copies to pinned buffer first → slower")


# ─────────────────────────────────────────────────────────────────────────────
# Standalone entry-point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    metrics = run(n_batches=100)
