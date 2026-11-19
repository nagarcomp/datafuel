"""
benchmark_formats.py — Tier 5b: Binary Format Read-Throughput Benchmark
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Measures standalone read throughput for each storage format without
any model forward pass — isolates pure I/O performance.

Formats compared:
  JPEG  — torchvision CIFAR100 (PIL.Image.open + decode per sample)
  NumPy — np.load(mmap_mode='r') with index slicing
  HDF5  — h5py sequential chunk reads
  LMDB  — memory-mapped B-tree (pickle.loads per sample)

Each format is exercised as a PyTorch DataLoader so the measurement
includes the full pipeline: read → decode → transform → batch.
"""

import sys
import os
import time
import pickle

import numpy as np
import h5py
import lmdb
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    DATA_DIR, BATCH_SIZE, SEED,
    NPY_IMAGES, NPY_LABELS, HDF5_PATH, LMDB_PATH,
    N_OPTIMAL_WORKERS, PREFETCH_FACTOR, PIN_MEMORY,
    BENCHMARK_BATCHES,
)
from src.utils import (
    seed_everything, get_transforms, save_results_json,
)
from src.convert_formats import convert_all


# ─────────────────────────────────────────────────────────────────────────────
# Custom Datasets for each format
# ─────────────────────────────────────────────────────────────────────────────

class NumpyDataset(Dataset):
    """Read from memory-mapped NumPy .npy arrays."""

    def __init__(self, transform=None):
        # mmap_mode='r' → OS memory-maps the file; pages in on demand
        self.images    = np.load(NPY_IMAGES, mmap_mode="r")  # (N, 32, 32, 3)
        self.labels    = np.load(NPY_LABELS, mmap_mode="r")
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # np slice returns a view (no copy) on mmap'd array
        img = self.images[idx]                      # (32, 32, 3) uint8
        img_pil = transforms.functional.to_pil_image(img)  # needed for torchvision transforms
        lbl = int(self.labels[idx])
        if self.transform:
            img_pil = self.transform(img_pil)
        return img_pil, lbl


class HDF5Dataset(Dataset):
    """Read from HDF5 file with chunked layout."""

    def __init__(self, transform=None):
        self.path      = HDF5_PATH
        self.transform = transform
        with h5py.File(self.path, "r") as f:
            self.n = len(f["labels"])

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        # Each worker opens its own file handle (required for multiprocessing)
        with h5py.File(self.path, "r") as f:
            img = f["images"][idx]                  # (32, 32, 3) uint8
            lbl = int(f["labels"][idx])

        img_pil = transforms.functional.to_pil_image(img)
        if self.transform:
            img_pil = self.transform(img_pil)
        return img_pil, lbl


class LMDBDataset(Dataset):
    """Read from LMDB memory-mapped B-tree."""

    def __init__(self, transform=None):
        self.path      = LMDB_PATH
        self.transform = transform
        self._env      = None   # opened lazily in each worker

        # Read length from a temporary handle
        env = lmdb.open(self.path, subdir=False, readonly=True,
                        lock=False, readahead=False, meminit=False)
        with env.begin() as txn:
            self.n = txn.stat()["entries"]
        env.close()

    def _get_env(self):
        """Lazy open — each DataLoader worker gets its own LMDB env."""
        if self._env is None:
            self._env = lmdb.open(
                self.path, subdir=False, readonly=True,
                lock=False, readahead=True, meminit=False,
            )
        return self._env

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        env = self._get_env()
        with env.begin(buffers=True) as txn:
            value = txn.get(str(idx).encode("ascii"))
        img_arr, lbl = pickle.loads(bytes(value))   # img_arr: (32,32,3) uint8

        img_pil = transforms.functional.to_pil_image(img_arr)
        if self.transform:
            img_pil = self.transform(img_pil)
        return img_pil, lbl


# ─────────────────────────────────────────────────────────────────────────────
# Benchmark runner
# ─────────────────────────────────────────────────────────────────────────────

def _measure_format_throughput(loader: DataLoader, label: str,
                                n_batches: int) -> dict:
    """Pure I/O throughput: batches pulled from loader, no model forward."""
    total  = 0
    t0     = time.perf_counter()

    for i, (data, _) in enumerate(loader):
        total += data.size(0)
        if i >= n_batches:
            break

    elapsed    = time.perf_counter() - t0
    throughput = total / elapsed if elapsed > 0 else 0

    print(f"    {label:<20} {throughput:>10,.0f} img/s   "
          f"({elapsed:.2f}s / {n_batches} batches)")
    return {
        "format":     label,
        "throughput": round(throughput, 2),
        "elapsed_s":  round(elapsed, 3),
        "n_batches":  n_batches,
        "total_images": total,
    }


def _build_loader(dataset: Dataset) -> DataLoader:
    kwargs = dict(
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=N_OPTIMAL_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=(N_OPTIMAL_WORKERS > 0),
    )
    if N_OPTIMAL_WORKERS > 0:
        kwargs["prefetch_factor"] = PREFETCH_FACTOR
    return DataLoader(dataset, **kwargs)


def run(n_batches: int = BENCHMARK_BATCHES) -> dict:
    """
    Benchmark all four storage formats and return a comparison dict.
    Calls convert_all() first if binary files do not exist.
    """
    seed_everything(SEED)
    print("\n" + "═"*60)
    print("  TIER 5 — Binary Format I/O Benchmark")
    print("═"*60)
    print(f"  {'Format':<20} {'Throughput':>12}   Notes")
    print("  " + "─"*55)

    # Ensure binary files exist
    convert_all(force=False)

    transform = get_transforms(train=True)
    results   = {}

    # ── JPEG (baseline format) ────────────────────────────────────────────
    jpeg_ds  = datasets.CIFAR100(DATA_DIR, train=True, download=True,
                                  transform=transform)
    jpeg_ldr = _build_loader(jpeg_ds)
    results["JPEG (PIL)"] = _measure_format_throughput(
        jpeg_ldr, "JPEG (PIL)", n_batches
    )

    # ── NumPy mmap ───────────────────────────────────────────────────────
    npy_ds   = NumpyDataset(transform=transform)
    npy_ldr  = _build_loader(npy_ds)
    results["NumPy mmap"] = _measure_format_throughput(
        npy_ldr, "NumPy mmap", n_batches
    )

    # ── HDF5 chunked ─────────────────────────────────────────────────────
    hdf5_ds  = HDF5Dataset(transform=transform)
    hdf5_ldr = _build_loader(hdf5_ds)
    results["HDF5 chunked"] = _measure_format_throughput(
        hdf5_ldr, "HDF5 chunked", n_batches
    )

    # ── LMDB ─────────────────────────────────────────────────────────────
    lmdb_ds  = LMDBDataset(transform=transform)
    lmdb_ldr = _build_loader(lmdb_ds)
    results["LMDB"] = _measure_format_throughput(
        lmdb_ldr, "LMDB", n_batches
    )

    # ── Summary ───────────────────────────────────────────────────────────
    baseline_tp = results["JPEG (PIL)"]["throughput"] or 1
    print("\n  ── Format Speedup Relative to JPEG ───────────────────")
    print(f"  {'Format':<22} {'img/s':>10} {'Speedup':>9}")
    print("  " + "─"*45)
    for name, m in results.items():
        sp = m["throughput"] / baseline_tp
        print(f"  {name:<22} {m['throughput']:>10,.0f} {sp:>9.2f}x")

    # Best format for Tier 6
    best_fmt = max(results, key=lambda k: results[k]["throughput"])
    print(f"\n  ★  Best format: {best_fmt} → used in Tier 6 Combined")

    summary = {
        "tier":    "Tier 5 — Binary Formats",
        "results": results,
        "best_format": best_fmt,
        "baseline_throughput": baseline_tp,
    }
    save_results_json(summary, "tier5_formats")
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Standalone entry-point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    summary = run()
