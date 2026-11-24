"""
mfu_metrics.py — Model FLOPs Utilisation (MFU) & Hardware FLOPs Utilisation (HFU)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

HPC-3 Reference  (Pages 51–55):
  "MFU = Actual FLOPs/sec ÷ Peak FLOPs/sec of all hardware"
  "A 50% MFU on 8 GPUs means you're achieving 50% of peak performance
   accounting for multi-GPU overhead."

Why this matters for DataFuel:
  When the data pipeline is a bottleneck (Tier 0), the CPU/GPU sits idle
  waiting for data batches → MFU is very LOW.
  After optimisation (Tier 6), data delivery is fast enough that compute
  dominates → MFU is HIGHER, approaching hardware capacity.

  This metric bridges the data-I/O project to the HPC-3 distributed
  training framework: fixing the data pipeline is a *prerequisite* for
  efficient distributed training (high MFU across many GPUs/workers).

Formula:
  FLOPs_per_batch = 2 × num_params × batch_size
                    (factor 2: one multiply + one add per weight, forward only)

  MFU = (FLOPs_per_batch / batch_time_s) / peak_FLOPS_device

Peak FLOP estimates (approximate, used as reference ceiling):
  CPU (Apple M-series, modern x86) ≈ 100–500 GFLOPS
  GPU (A100 bfloat16)              ≈ 312 TFLOPS
"""

import os
import time
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import DEVICE, BATCH_SIZE, BENCHMARK_BATCHES, WARMUP_BATCHES


# ─────────────────────────────────────────────────────────────────────────────
# Peak hardware FLOP estimates (GFLOPS)
# These are approximate reference ceilings used to compute utilisation ratios.
# ─────────────────────────────────────────────────────────────────────────────

_PEAK_GFLOPS: Dict[str, float] = {
    # CPU estimates (conservative — single-thread effective throughput)
    "cpu_apple_m1":   200.0,
    "cpu_apple_m2":   300.0,
    "cpu_apple_m3":   400.0,
    "cpu_modern_x86": 150.0,
    "cpu_default":    100.0,     # safe lower bound for any modern CPU
    # GPU estimates (fp32 effective, not peak bf16)
    "cuda_a100":     19500.0,    # 19.5 TFLOPS fp32
    "cuda_v100":      7000.0,
    "cuda_3090":     17500.0,
    "cuda_default":   5000.0,    # safe lower bound for any CUDA GPU
}


def _detect_peak_gflops(device: str = DEVICE) -> float:
    """
    Auto-detect approximate peak GFLOPS for the current device.

    On CPU uses platform heuristics; on GPU reads CUDA device name.
    Returns a conservative lower-bound to avoid inflating MFU numbers.
    """
    if device == "cpu":
        import platform, multiprocessing
        plat = platform.processor().lower() + platform.machine().lower()
        cores = multiprocessing.cpu_count()
        if "apple" in plat or "arm" in plat:
            if cores >= 12:
                return _PEAK_GFLOPS["cpu_apple_m3"]
            elif cores >= 8:
                return _PEAK_GFLOPS["cpu_apple_m2"]
            else:
                return _PEAK_GFLOPS["cpu_apple_m1"]
        return _PEAK_GFLOPS["cpu_default"]

    # CUDA device
    name = torch.cuda.get_device_name(0).lower() if torch.cuda.is_available() else ""
    if "a100" in name:
        return _PEAK_GFLOPS["cuda_a100"]
    if "v100" in name:
        return _PEAK_GFLOPS["cuda_v100"]
    if "3090" in name:
        return _PEAK_GFLOPS["cuda_3090"]
    return _PEAK_GFLOPS["cuda_default"]


def count_model_flops(model: nn.Module, batch_size: int = BATCH_SIZE) -> float:
    """
    Estimate FLOPs for one forward pass through the model.

    Uses the standard approximation:
      FLOPs ≈ 2 × num_trainable_params × batch_size

    The factor 2 accounts for one multiply + one accumulate per weight.
    For a frozen backbone, only the FC head is counted as 'active'.
    For MFU purposes we count ALL parameters (forward pass uses all).

    Returns FLOPs as a float (not GFLOPS).
    """
    total_params = sum(p.numel() for p in model.parameters())
    # Forward pass: 2 MAC per parameter per sample
    flops = 2 * total_params * batch_size
    return float(flops)


def compute_mfu(
    model: nn.Module,
    loader: DataLoader,
    n_batches: int = BENCHMARK_BATCHES,
    warmup: int = WARMUP_BATCHES,
    device: str = DEVICE,
    peak_gflops: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Measure MFU (Model FLOPs Utilisation) for the given loader + model.

    HPC-3 definition (pages 51–55):
      MFU = (achieved_flops_per_sec) / (peak_hardware_flops_per_sec)

    Args:
        model       : The PyTorch model (used for FLOPs estimation)
        loader      : DataLoader to benchmark
        n_batches   : Number of timed batches
        warmup      : Warmup batches (discarded)
        device      : 'cpu' or 'cuda'
        peak_gflops : Override auto-detected peak (in GFLOPS)

    Returns dict with:
        mfu            : MFU as a fraction 0–1
        mfu_pct        : MFU as percentage
        hfu_pct        : HFU (includes data loading overhead in denominator)
        flops_per_batch: estimated FLOPs per batch
        achieved_gflops: achieved throughput GFLOPS
        peak_gflops    : reference peak used
        throughput_imgs: images/second
        load_pct       : fraction of time spent in data loading
        compute_pct    : fraction of time spent in forward pass
    """
    if peak_gflops is None:
        peak_gflops = _detect_peak_gflops(device)

    flops_per_batch = count_model_flops(model, batch_size=loader.batch_size or BATCH_SIZE)

    model.eval()
    load_times: list = []
    fwd_times: list  = []
    total_imgs = 0

    with torch.no_grad():
        it = iter(loader)

        # Warmup
        for _ in range(warmup):
            try:
                data, _ = next(it)
                _ = model(data.to(device))
            except StopIteration:
                it = iter(loader)

        # Timed measurement
        t_wall_start = time.perf_counter()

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

        t_wall = time.perf_counter() - t_wall_start

    total_load = sum(load_times)
    total_fwd  = sum(fwd_times)
    total_other = max(t_wall - total_load - total_fwd, 0.0)

    # Achieved compute throughput: FLOPs done / time spent in forward pass only
    # (MFU: excludes data loading stall time from denominator)
    total_flops = flops_per_batch * n_batches
    achieved_gflops_compute = (total_flops / total_fwd / 1e9) if total_fwd > 0 else 0.0

    # MFU: compute-only time
    mfu = achieved_gflops_compute / peak_gflops if peak_gflops > 0 else 0.0

    # HFU: wall-clock time (includes I/O stalls — the "honest" number)
    achieved_gflops_wall = (total_flops / t_wall / 1e9) if t_wall > 0 else 0.0
    hfu = achieved_gflops_wall / peak_gflops if peak_gflops > 0 else 0.0

    throughput = total_imgs / t_wall if t_wall > 0 else 0.0

    load_pct    = 100 * total_load  / t_wall if t_wall > 0 else 0.0
    compute_pct = 100 * total_fwd   / t_wall if t_wall > 0 else 0.0
    other_pct   = 100 * total_other / t_wall if t_wall > 0 else 0.0

    return {
        "mfu":              round(mfu, 6),
        "mfu_pct":          round(mfu * 100, 4),
        "hfu":              round(hfu, 6),
        "hfu_pct":          round(hfu * 100, 4),
        "flops_per_batch":  flops_per_batch,
        "achieved_gflops_compute": round(achieved_gflops_compute, 4),
        "achieved_gflops_wall":    round(achieved_gflops_wall, 4),
        "peak_gflops":      peak_gflops,
        "throughput_imgs":  round(throughput, 2),
        "load_pct":         round(load_pct, 2),
        "compute_pct":      round(compute_pct, 2),
        "other_pct":        round(other_pct, 2),
        "total_wall_s":     round(t_wall, 3),
        "n_batches":        n_batches,
    }


def run_mfu_sweep(
    tier_loaders: Dict[str, DataLoader],
    model: nn.Module,
    n_batches: int = BENCHMARK_BATCHES,
    device: str = DEVICE,
) -> Dict[str, Dict]:
    """
    Compute MFU for every tier loader and return a comparison dict.

    Args:
        tier_loaders : {"Tier 0 — Baseline": loader0, "Tier 6 — Combined": loader6, ...}
        model        : shared frozen model
        n_batches    : batches per measurement

    Returns dict of tier_label → mfu_metrics
    """
    peak_gflops = _detect_peak_gflops(device)
    print(f"\n  ── MFU/HFU Analysis (peak_device ≈ {peak_gflops:.0f} GFLOPS) ───────────")
    print(f"  {'Tier':<30} {'MFU%':>8} {'HFU%':>8} {'Load%':>8} {'Compute%':>10} {'img/s':>10}")
    print("  " + "─" * 76)

    results = {}
    for label, loader in tier_loaders.items():
        m = compute_mfu(model, loader, n_batches=n_batches,
                        device=device, peak_gflops=peak_gflops)
        results[label] = m
        bar = "█" * max(1, int(m["hfu_pct"] * 2))
        print(f"  {label:<30} {m['mfu_pct']:>7.3f}% {m['hfu_pct']:>7.3f}% "
              f"{m['load_pct']:>7.1f}% {m['compute_pct']:>9.1f}% "
              f"{m['throughput_imgs']:>9,.0f}  {bar}")

    print()
    print("  HPC-3 Insight (Pages 51–55):")
    print("    MFU = compute-time-based utilisation (excludes I/O stalls)")
    print("    HFU = wall-clock utilisation (includes data loading overhead)")
    print("    Large (MFU - HFU) gap → data pipeline is the bottleneck.")
    print()
    return results
