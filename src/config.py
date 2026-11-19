"""
config.py — Centralised configuration for DataFuel benchmarking suite.

All hyper-parameters, paths, and hardware-aware defaults live here so
every other module imports from a single source of truth.
"""

import os
import multiprocessing
import torch

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR    = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
RAW_DIR     = os.path.join(RESULTS_DIR, "raw")
PLOTS_DIR   = os.path.join(RESULTS_DIR, "plots")

# Binary format output paths
NPY_IMAGES  = os.path.join(DATA_DIR, "cifar100_images.npy")
NPY_LABELS  = os.path.join(DATA_DIR, "cifar100_labels.npy")
HDF5_PATH   = os.path.join(DATA_DIR, "cifar100.h5")
LMDB_PATH   = os.path.join(DATA_DIR, "cifar100.lmdb")

# Profiler traces
TRACE_BASELINE   = os.path.join(RESULTS_DIR, "trace_baseline.json")
TRACE_OPTIMISED  = os.path.join(RESULTS_DIR, "trace_optimised.json")

# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────
DATASET         = "CIFAR100"          # primary dataset
NUM_CLASSES     = 100
BATCH_SIZE      = 64
IMAGE_SIZE      = 32                  # CIFAR-100 native resolution

# CIFAR-100 channel statistics (pre-computed)
CIFAR100_MEAN   = [0.5071, 0.4867, 0.4408]
CIFAR100_STD    = [0.2675, 0.2565, 0.2761]

# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────
MODEL_BACKBONE  = "resnet18"          # frozen backbone — compute is CONSTANT
FREEZE_BACKBONE = True                # only FC layer is trained

# ─────────────────────────────────────────────────────────────────────────────
# Hardware-aware defaults
# ─────────────────────────────────────────────────────────────────────────────
PHYSICAL_CORES   = multiprocessing.cpu_count()
# Sensible worker sweep — capped to avoid over-subscription on small laptops
WORKER_SWEEP     = sorted({0, 2, 4, min(8, PHYSICAL_CORES)})
N_OPTIMAL_WORKERS = max(2, PHYSICAL_CORES // 2)   # used by Tiers 2-6
PREFETCH_FACTOR  = 4
PIN_MEMORY       = True               # set False automatically if no CUDA

DEVICE           = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu":
    PIN_MEMORY = False               # pin_memory has no benefit on CPU-only

# ─────────────────────────────────────────────────────────────────────────────
# Benchmark settings
# ─────────────────────────────────────────────────────────────────────────────
BENCHMARK_BATCHES   = 100            # batches per throughput measurement
WARMUP_BATCHES      = 5              # thrown away before timing starts
N_EPOCHS            = 3              # epochs for per-tier timing
SEED                = 42

# ─────────────────────────────────────────────────────────────────────────────
# LMDB map size (bytes) — 2 GB is generous for CIFAR-100 (~150 MB actual)
# ─────────────────────────────────────────────────────────────────────────────
LMDB_MAP_SIZE = 2 * 1024 ** 3

# ─────────────────────────────────────────────────────────────────────────────
# Ensure output directories exist
# ─────────────────────────────────────────────────────────────────────────────
for _d in [DATA_DIR, RAW_DIR, PLOTS_DIR]:
    os.makedirs(_d, exist_ok=True)
