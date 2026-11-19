"""
convert_formats.py — Tier 5a: Convert CIFAR-100 to Binary Storage Formats
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

HPC Concept: Cache-Friendly Data Layouts & Memory-Mapped I/O
             Replaces per-image JPEG files (PIL open+decode on every
             access) with pre-decoded, contiguous binary arrays that the
             OS can memory-map — avoiding system call overhead entirely.

Curriculum link: HPC-1 Week 2-4 — AoS vs SoA, cache-line utilisation,
                 memory-mapped I/O, sequential vs random access patterns.

Formats produced:
  1. NumPy .npy — contiguous C-order array; OS mmap_mode='r' on read
  2. HDF5 (chunked) — chunk = 1 batch; sequential access aligned to
                       chunk boundaries → no wasted reads
  3. LMDB — memory-mapped B-tree; O(log n) random access with minimal
              system calls; fastest for shuffled access patterns

Data layout note:
  CIFAR-100: 50 000 images, 32×32×3 uint8
  Stored as (N, 32, 32, 3) — HWC layout matching PIL output
  Loaded as (N, 3, 32, 32) — CHW layout expected by PyTorch
  Conversion: torch tensor transforms handle the reshape

Usage:
    python -m src.convert_formats          # convert all formats
    python -m src.convert_formats --npy    # only NumPy
    python -m src.convert_formats --hdf5   # only HDF5
    python -m src.convert_formats --lmdb   # only LMDB
"""

import sys
import os
import time
import pickle
import argparse

import numpy as np
import h5py
import lmdb
import psutil
from torchvision import datasets

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    DATA_DIR, NPY_IMAGES, NPY_LABELS,
    HDF5_PATH, LMDB_PATH, LMDB_MAP_SIZE, BATCH_SIZE,
)


# ─────────────────────────────────────────────────────────────────────────────
# Step 0: load raw dataset (PIL images)
# ─────────────────────────────────────────────────────────────────────────────

def _load_raw_cifar100() -> tuple:
    """Return (images_ndarray, labels_ndarray) from torchvision CIFAR-100."""
    print("  Loading raw CIFAR-100 from torchvision (may auto-download) ...")
    raw = datasets.CIFAR100(root=DATA_DIR, train=True, download=True)
    t0  = time.perf_counter()

    images = np.stack([np.array(img) for img, _ in raw])   # (50000, 32, 32, 3) uint8
    labels = np.array([lbl for _, lbl in raw], dtype=np.int64)

    elapsed = time.perf_counter() - t0
    print(f"  ✓  Raw load: {len(raw):,} images | "
          f"shape={images.shape} | dtype={images.dtype} | {elapsed:.1f}s")
    return images, labels


# ─────────────────────────────────────────────────────────────────────────────
# Format 1: NumPy .npy (memory-mapped on read)
# ─────────────────────────────────────────────────────────────────────────────

def convert_numpy(images: np.ndarray, labels: np.ndarray) -> None:
    """
    Save images and labels as separate .npy files.

    Read-back uses mmap_mode='r' — the OS memory-maps the file and
    pages in only the requested rows on demand.  For sequential access
    (DataLoader with no shuffle) this is essentially free.
    """
    print(f"\n  [Format 1] Writing NumPy .npy files ...")
    t0 = time.perf_counter()

    np.save(NPY_IMAGES, images)
    np.save(NPY_LABELS, labels)

    elapsed = time.perf_counter() - t0
    img_mb  = os.path.getsize(NPY_IMAGES) / 1_048_576
    lbl_mb  = os.path.getsize(NPY_LABELS) / 1_048_576

    print(f"  ✓  {NPY_IMAGES}  ({img_mb:.1f} MB)")
    print(f"  ✓  {NPY_LABELS}  ({lbl_mb:.1f} MB)")
    print(f"     Write time: {elapsed:.2f}s  |  "
          f"Read: np.load(path, mmap_mode='r') for zero-copy")


# ─────────────────────────────────────────────────────────────────────────────
# Format 2: HDF5 (chunked for batch-aligned sequential reads)
# ─────────────────────────────────────────────────────────────────────────────

def convert_hdf5(images: np.ndarray, labels: np.ndarray,
                 chunk_size: int = BATCH_SIZE) -> None:
    """
    Write HDF5 file with batch-aligned chunk shape.

    Chunk = (batch_size, 32, 32, 3) → one DataLoader batch = one HDF5 chunk
    read.  No wasted I/O for sequential access.  HDF5 also supports
    transparent compression (not used here — decode cost outweighs gain).
    """
    print(f"\n  [Format 2] Writing HDF5 (chunk={chunk_size}) ...")
    t0     = time.perf_counter()

    with h5py.File(HDF5_PATH, "w") as f:
        f.create_dataset(
            "images",
            data=images,
            chunks=(chunk_size, images.shape[1], images.shape[2], images.shape[3]),
            dtype=np.uint8,
        )
        f.create_dataset(
            "labels",
            data=labels,
            chunks=(chunk_size,),
            dtype=np.int64,
        )
        # Metadata
        f.attrs["n_samples"]  = len(images)
        f.attrs["chunk_size"] = chunk_size
        f.attrs["dataset"]    = "CIFAR-100"

    elapsed = time.perf_counter() - t0
    size_mb = os.path.getsize(HDF5_PATH) / 1_048_576

    print(f"  ✓  {HDF5_PATH}  ({size_mb:.1f} MB)")
    print(f"     chunk=({chunk_size},32,32,3) | Write time: {elapsed:.2f}s")
    print(f"     HPC note: chunk boundary = DataLoader batch boundary → "
          f"minimal read amplification")


# ─────────────────────────────────────────────────────────────────────────────
# Format 3: LMDB (memory-mapped B-tree; fastest random access)
# ─────────────────────────────────────────────────────────────────────────────

def convert_lmdb(images: np.ndarray, labels: np.ndarray) -> None:
    """
    Write all samples into an LMDB database.

    LMDB (Lightning Memory-Mapped Database) uses a copy-on-write B-tree
    stored in a single memory-mapped file.  Reads hit the OS page cache
    after the first access — subsequent epochs pay zero disk I/O.
    Shuffled random access in O(log n) with no seek penalties.
    """
    print(f"\n  [Format 3] Writing LMDB ...")
    t0 = time.perf_counter()

    env = lmdb.open(LMDB_PATH, map_size=LMDB_MAP_SIZE, subdir=False)

    with env.begin(write=True) as txn:
        for i in range(len(images)):
            key   = str(i).encode("ascii")
            value = pickle.dumps((images[i], int(labels[i])), protocol=4)
            txn.put(key, value)

            if (i + 1) % 10_000 == 0:
                print(f"     Written {i + 1:,} / {len(images):,} samples ...")

    env.close()

    elapsed = time.perf_counter() - t0
    size_mb = os.path.getsize(LMDB_PATH) / 1_048_576

    print(f"  ✓  {LMDB_PATH}  ({size_mb:.1f} MB)")
    print(f"     Write time: {elapsed:.2f}s")
    print(f"     HPC note: memory-mapped B-tree; OS pages in on first access,")
    print(f"               subsequent epochs hit page cache → near-zero disk I/O")


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def convert_all(force: bool = False) -> None:
    """Convert CIFAR-100 to all binary formats. Skip if files exist."""
    all_exist = (
        os.path.exists(NPY_IMAGES) and
        os.path.exists(HDF5_PATH)  and
        os.path.exists(LMDB_PATH)
    )
    if all_exist and not force:
        print("  ✓  All binary format files already exist. "
              "Pass force=True to regenerate.")
        return

    print("\n" + "═"*60)
    print("  FORMAT CONVERSION: CIFAR-100 → NumPy / HDF5 / LMDB")
    print("═"*60)
    print(f"  Output directory: {DATA_DIR}")
    print(f"  Est. total disk  : ~600 MB across all formats")

    rss_before = psutil.Process().memory_info().rss / 1_073_741_824
    images, labels = _load_raw_cifar100()
    rss_after  = psutil.Process().memory_info().rss / 1_073_741_824
    print(f"  RAM used for raw arrays: {rss_after - rss_before:.2f} GB")

    convert_numpy(images, labels)
    convert_hdf5(images, labels)
    convert_lmdb(images, labels)

    print("\n  ✓  All formats written successfully.")
    print("     Next step: run benchmark_formats.py to compare read throughput")


# ─────────────────────────────────────────────────────────────────────────────
# Standalone entry-point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert CIFAR-100 to binary formats")
    parser.add_argument("--npy",   action="store_true", help="Convert to NumPy only")
    parser.add_argument("--hdf5",  action="store_true", help="Convert to HDF5 only")
    parser.add_argument("--lmdb",  action="store_true", help="Convert to LMDB only")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files")
    args = parser.parse_args()

    if args.npy or args.hdf5 or args.lmdb:
        images, labels = _load_raw_cifar100()
        if args.npy:
            convert_numpy(images, labels)
        if args.hdf5:
            convert_hdf5(images, labels)
        if args.lmdb:
            convert_lmdb(images, labels)
    else:
        convert_all(force=args.force)
