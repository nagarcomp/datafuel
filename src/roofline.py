"""
roofline.py — Roofline Model Analysis for DataFuel Tiers
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

HPC-3 Reference  (Pages 61–70):
  "For a given GPU with:
    Peak compute throughput: C GFLOPs/second
    Peak memory bandwidth:   B GB/second
    Arithmetic intensity:    I = FLOPs / Bytes
  The maximum achievable performance is: P = min(C, B × I) GFLOPs/second"

  "Memory-bound kernels: low arithmetic intensity — optimisation must
   reduce memory traffic (increase arithmetic intensity)."

  "Compute-bound kernels: high arithmetic intensity — optimisation must
   improve instruction throughput."

Application to DataFuel:
  The data loading pipeline is PURELY memory-bound: it reads bytes from
  disk/LMDB/RAM, performs minimal FLOPs (decode + normalise), and feeds
  tensors to the model.

  Arithmetic Intensity (AI) of data loading:
    AI = FLOPs_per_batch / bytes_read_per_batch

  For JPEG decode:    AI ≈ 2–5 ops/byte    → deep memory-bound
  For LMDB raw read:  AI ≈ 0.5–2 ops/byte  → extremely memory-bound
  For RAM cache read: AI ≈ 10–20 ops/byte  → approaching normalise compute

  As we optimise (Tier 0 → Tier 6):
    - Memory traffic per sample decreases (binary formats, caching)
    - Effective bandwidth increases (mmap, pin_memory)
    → Both raise the operating point on the Roofline chart

Roofline chart axes:
  X: Arithmetic Intensity (ops/byte), log scale
  Y: Achieved performance (GFLOPS), log scale
  Lines: memory-bandwidth roof, compute ceiling
  Points: each tier plotted as a scatter point
"""

import os
import sys
import time
import math
import platform
import multiprocessing
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import psutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import DEVICE, BATCH_SIZE, BENCHMARK_BATCHES, WARMUP_BATCHES, IMAGE_SIZE
from src.mfu_metrics import count_model_flops, _detect_peak_gflops


# ─────────────────────────────────────────────────────────────────────────────
# Hardware specs (approximate, used as Roofline ceilings)
# ─────────────────────────────────────────────────────────────────────────────

def _detect_memory_bandwidth_gbps(device: str = DEVICE) -> float:
    """
    Estimate peak memory bandwidth (GB/s) for the current device.

    HPC-3 notes the ridge point = peak_compute / peak_bandwidth.
    For CPU: main memory BW typically 25–200 GB/s.
    For GPU (A100 HBM2e): ~2000 GB/s.
    """
    if device == "cpu":
        plat = platform.processor().lower() + platform.machine().lower()
        cores = multiprocessing.cpu_count()
        if "apple" in plat or "arm" in plat:
            if cores >= 12:
                return 400.0   # Apple M3 Pro/Max
            elif cores >= 8:
                return 300.0   # Apple M2
            else:
                return 200.0   # Apple M1
        return 50.0            # generic x86 DDR4
    # GPU
    name = torch.cuda.get_device_name(0).lower() if torch.cuda.is_available() else ""
    if "a100" in name:
        return 2000.0
    if "v100" in name:
        return 900.0
    if "3090" in name:
        return 936.0
    return 500.0               # conservative GPU default


# ─────────────────────────────────────────────────────────────────────────────
# Per-tier arithmetic intensity estimation
# ─────────────────────────────────────────────────────────────────────────────

# Bytes per sample for each format (empirical estimates)
# CIFAR-100: 32×32×3 = 3072 bytes raw; JPEG compressed ≈ 1.5–3 KB on disk
_BYTES_PER_SAMPLE: Dict[str, float] = {
    "JPEG (PIL)":       2500.0,   # JPEG compressed from disk (~2.5 KB)
    "NumPy mmap":       3072.0,   # raw uint8, mmap'd — full raw read
    "HDF5 chunked":     3200.0,   # slight overhead from HDF5 metadata
    "LMDB":             3200.0,   # pickle-serialised raw array
    "RAM cache":         200.0,   # already decoded tensor; only tensor copy (~200 bytes in cache line)
    "Pinned memory":    3072.0,   # same as raw + DMA copy savings
    "Prefetch":         3072.0,   # overlap hides latency, bytes same
}

# FLOPs per sample for each format's decode + normalise pipeline
# Normalise: 2 ops per pixel per channel = 2 × 32 × 32 × 3 = 6,144 ops
# JPEG decode: ~8 ops per pixel (DCT) = 8 × 32 × 32 × 3 = 24,576 ops
# PIL crop/flip: ~2 ops per pixel = 6,144 ops
_DECODE_FLOPS_PER_SAMPLE: Dict[str, float] = {
    "JPEG (PIL)":       24_576 + 6_144 + 6_144,   # JPEG DCT + augment + normalise
    "NumPy mmap":        6_144 + 6_144,            # PIL convert + normalise
    "HDF5 chunked":      6_144 + 6_144,
    "LMDB":              6_144 + 6_144,
    "RAM cache":         6_144,                    # already tensor: only normalise
    "Pinned memory":    12_288,
    "Prefetch":         12_288,
}

# Map tier labels to format names
_TIER_FORMAT_MAP: Dict[str, str] = {
    "Tier 0 — Baseline":      "JPEG (PIL)",
    "Tier 1 — Multi-Worker":  "JPEG (PIL)",
    "Tier 2 — Prefetch":      "Prefetch",
    "Tier 3 — Pinned Memory": "Pinned memory",
    "Tier 4 — Dataset Cache": "RAM cache",
    "Tier 5 — LMDB":          "LMDB",
    "Tier 6 — Combined":      "RAM cache",
}


def compute_arithmetic_intensity(tier_label: str) -> Tuple[float, float, float]:
    """
    Compute arithmetic intensity for a given tier.

    Returns (flops_per_sample, bytes_per_sample, arithmetic_intensity)

    HPC-3 definition:
      AI = Total FLOPs / Total Bytes accessed from memory
    """
    fmt = _TIER_FORMAT_MAP.get(tier_label, "JPEG (PIL)")
    flops = _DECODE_FLOPS_PER_SAMPLE.get(fmt, 12_288)
    bytes = _BYTES_PER_SAMPLE.get(fmt, 3072.0)
    ai = flops / bytes if bytes > 0 else 0.0
    return flops, bytes, ai


def measure_roofline_point(
    loader: DataLoader,
    model: nn.Module,
    tier_label: str,
    n_batches: int = BENCHMARK_BATCHES,
    warmup: int = WARMUP_BATCHES,
    device: str = DEVICE,
) -> Dict[str, Any]:
    """
    Measure the actual achieved GFLOPS and compute arithmetic intensity
    for one tier, returning a point to plot on the Roofline chart.

    The measured 'achieved_gflops' is the data-pipeline throughput
    expressed in GFLOPS (decode FLOPs / wall-clock time).
    """
    bs = loader.batch_size or BATCH_SIZE
    flops_per_sample, bytes_per_sample, ai = compute_arithmetic_intensity(tier_label)
    model_flops_per_batch = count_model_flops(model, batch_size=bs)

    model.eval()
    total_imgs = 0
    load_times: List[float] = []
    fwd_times: List[float]  = []

    with torch.no_grad():
        it = iter(loader)
        for _ in range(warmup):
            try:
                data, _ = next(it)
                _ = model(data.to(device))
            except StopIteration:
                it = iter(loader)

        t_start = time.perf_counter()
        for _ in range(n_batches):
            try:
                t0 = time.perf_counter()
                data, _ = next(it)
                t1 = time.perf_counter()
                _ = model(data.to(device))
                t2 = time.perf_counter()
                load_times.append(t1 - t0)
                fwd_times.append(t2 - t1)
                total_imgs += data.size(0)
            except StopIteration:
                it = iter(loader)
        t_wall = time.perf_counter() - t_start

    total_load = sum(load_times)
    total_fwd  = sum(fwd_times)
    throughput = total_imgs / t_wall if t_wall > 0 else 0.0

    # Data-pipeline GFLOPS: decode FLOPs delivered per wall second
    pipeline_flops = flops_per_sample * total_imgs
    achieved_gflops_pipeline = (pipeline_flops / t_wall / 1e9) if t_wall > 0 else 0.0

    # Model compute GFLOPS: forward-pass FLOPs per forward-pass second
    achieved_gflops_model = (model_flops_per_batch * n_batches / total_fwd / 1e9) \
                             if total_fwd > 0 else 0.0

    load_pct    = 100 * total_load / t_wall if t_wall > 0 else 0.0
    compute_pct = 100 * total_fwd  / t_wall if t_wall > 0 else 0.0

    return {
        "tier_label":               tier_label,
        "arithmetic_intensity":     round(ai, 4),
        "flops_per_sample":         flops_per_sample,
        "bytes_per_sample":         bytes_per_sample,
        "achieved_gflops_pipeline": round(achieved_gflops_pipeline, 4),
        "achieved_gflops_model":    round(achieved_gflops_model, 4),
        "throughput_imgs":          round(throughput, 2),
        "load_pct":                 round(load_pct, 2),
        "compute_pct":              round(compute_pct, 2),
        "total_wall_s":             round(t_wall, 3),
    }


def run_roofline_analysis(
    tier_loaders: Dict[str, DataLoader],
    model: nn.Module,
    n_batches: int = BENCHMARK_BATCHES,
    device: str = DEVICE,
) -> Dict[str, Any]:
    """
    Run Roofline analysis across all tiers.

    Returns a dict with:
      peak_compute_gflops : hardware compute ceiling
      peak_bandwidth_gbps : memory bandwidth ceiling
      ridge_point_ai      : minimum AI to be compute-bound
      tier_points         : list of per-tier roofline measurements
    """
    peak_compute  = _detect_peak_gflops(device)
    peak_bw       = _detect_memory_bandwidth_gbps(device)
    ridge_point   = peak_compute / peak_bw if peak_bw > 0 else float("inf")

    print("\n" + "═" * 65)
    print("  ROOFLINE MODEL ANALYSIS  (HPC-3, Pages 61–70)")
    print("═" * 65)
    print(f"  Device             : {device.upper()}")
    print(f"  Peak compute       : {peak_compute:.0f} GFLOPS")
    print(f"  Peak bandwidth     : {peak_bw:.0f} GB/s")
    print(f"  Ridge point        : {ridge_point:.2f} ops/byte")
    print(f"  (kernels with AI < {ridge_point:.2f} are MEMORY-BOUND)\n")
    print(f"  {'Tier':<28} {'AI':>8} {'GFLOPS':>10} {'Load%':>8} {'Region'}")
    print("  " + "─" * 65)

    tier_points = []
    for label, loader in tier_loaders.items():
        pt = measure_roofline_point(loader, model, label,
                                    n_batches=n_batches, device=device)
        ai       = pt["arithmetic_intensity"]
        gflops   = pt["achieved_gflops_pipeline"]
        region   = "COMPUTE-BOUND" if ai >= ridge_point else "memory-bound"
        bar_len  = max(1, int(ai * 3))
        bar      = "▓" * min(bar_len, 30)
        print(f"  {label:<28} {ai:>7.2f}  {gflops:>9.3f}  {pt['load_pct']:>7.1f}%  {region}  {bar}")
        tier_points.append(pt)

    print()
    print("  HPC-3 Roofline Insight:")
    print(f"    All data-loading tiers have AI < {ridge_point:.1f} ops/byte → MEMORY-BOUND.")
    print("    Optimisations reduce bytes per sample (binary formats, caching)")
    print("    or increase effective bandwidth (pin_memory, prefetch),")
    print("    raising the Roofline operating point without adding FLOPs.")

    return {
        "peak_compute_gflops": peak_compute,
        "peak_bandwidth_gbps": peak_bw,
        "ridge_point_ai":      round(ridge_point, 4),
        "device":              device,
        "tier_points":         tier_points,
    }
