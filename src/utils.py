"""
utils.py — Shared helper utilities used across all DataFuel tiers.

Provides:
  * seed_everything()        — deterministic reproducibility
  * get_model()              — frozen ResNet-18 with 100-class head
  * get_transforms()         — CIFAR-100 normalised transform
  * measure_throughput()     — standardised img/s timing loop
  * SystemMonitor            — background psutil CPU/mem/disk sampler
  * pretty_print_results()   — console table display
  * save_results_json()      — persist benchmark result dict to JSON
"""

import os
import json
import time
import random
import threading
from datetime import datetime
from typing import Dict, Any, Optional

import numpy as np
import psutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

from src.config import (
    CIFAR100_MEAN, CIFAR100_STD, NUM_CLASSES, SEED,
    BENCHMARK_BATCHES, WARMUP_BATCHES, DEVICE, RAW_DIR,
)


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────────────────────

def seed_everything(seed: int = SEED) -> None:
    """Pin all random states so runs are reproducible across tiers."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ─────────────────────────────────────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────────────────────────────────────

def get_transforms(train: bool = True) -> transforms.Compose:
    """
    Returns the standard CIFAR-100 transform pipeline.

    Train: random horizontal flip + normalise
    Val  : normalise only
    """
    ops = [transforms.ToTensor(),
           transforms.Normalize(mean=CIFAR100_MEAN, std=CIFAR100_STD)]
    if train:
        ops = [transforms.RandomHorizontalFlip(),
               transforms.RandomCrop(32, padding=4)] + ops
    return transforms.Compose(ops)


# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────

def get_model(device: str = DEVICE) -> nn.Module:
    """
    Returns ResNet-18 with:
      - Backbone FROZEN (compute is constant across all tiers)
      - FC head replaced for 100-class CIFAR-100 output

    Freezing the backbone ensures all variation in epoch time
    is attributable SOLELY to the data pipeline — the core
    scientific control in this benchmarking study.
    """
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Freeze all backbone parameters
    for param in model.parameters():
        param.requires_grad = False

    # Replace classification head — only this layer will train
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

    return model.to(device)


# ─────────────────────────────────────────────────────────────────────────────
# Core measurement primitive
# ─────────────────────────────────────────────────────────────────────────────

def measure_throughput(
    loader: DataLoader,
    model: nn.Module,
    n_batches: int = BENCHMARK_BATCHES,
    warmup: int = WARMUP_BATCHES,
    device: str = DEVICE,
) -> Dict[str, float]:
    """
    Measures data-pipeline throughput with a frozen model.

    Returns a dict with:
      * throughput   — images per second
      * epoch_time   — wall-clock seconds for n_batches
      * avg_load_ms  — average per-batch data-loading time (ms)
      * avg_fwd_ms   — average per-batch forward-pass time (ms)
    """
    model.eval()
    batch_load_times = []
    batch_fwd_times  = []
    total_images     = 0

    with torch.no_grad():
        it = iter(loader)

        # ── Warmup: not timed ──────────────────────────────────────────────
        for _ in range(warmup):
            try:
                data, _ = next(it)
                _ = model(data.to(device))
            except StopIteration:
                it = iter(loader)

        # ── Timed measurement ──────────────────────────────────────────────
        t_total_start = time.perf_counter()

        for i in range(n_batches):
            try:
                t0 = time.perf_counter()
                data, _ = next(it)
                t1 = time.perf_counter()
                _ = model(data.to(device))
                t2 = time.perf_counter()

                batch_load_times.append((t1 - t0) * 1000)
                batch_fwd_times.append((t2 - t1) * 1000)
                total_images += data.size(0)

            except StopIteration:
                it = iter(loader)

        t_total = time.perf_counter() - t_total_start

    throughput  = total_images / t_total if t_total > 0 else 0
    avg_load_ms = float(np.mean(batch_load_times)) if batch_load_times else 0
    avg_fwd_ms  = float(np.mean(batch_fwd_times))  if batch_fwd_times  else 0

    return {
        "throughput":  round(throughput, 2),
        "epoch_time":  round(t_total, 3),
        "avg_load_ms": round(avg_load_ms, 3),
        "avg_fwd_ms":  round(avg_fwd_ms, 3),
        "total_images": total_images,
        "n_batches":    n_batches,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Background system monitor
# ─────────────────────────────────────────────────────────────────────────────

class SystemMonitor:
    """
    Samples CPU %, RSS memory, and disk I/O counters at a fixed interval
    in a background thread while the main benchmark runs.

    Usage:
        mon = SystemMonitor(interval=0.5)
        mon.start()
        ... run benchmark ...
        stats = mon.stop()
    """

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self._proc   = psutil.Process()
        self._thread : Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # Time-series lists
        self.timestamps  : list = []
        self.cpu_pct     : list = []
        self.rss_mb      : list = []
        self.disk_read_mb: list = []
        self.disk_write_mb: list = []

        self._prev_disk_read  = 0
        self._prev_disk_write = 0

    def _sample(self):
        while not self._stop_event.is_set():
            ts   = time.perf_counter()
            cpu  = psutil.cpu_percent(interval=None)
            rss  = self._proc.memory_info().rss / 1_048_576  # bytes → MB

            counters = psutil.disk_io_counters()
            dr = (counters.read_bytes  - self._prev_disk_read)  / 1_048_576
            dw = (counters.write_bytes - self._prev_disk_write) / 1_048_576
            self._prev_disk_read  = counters.read_bytes
            self._prev_disk_write = counters.write_bytes

            self.timestamps.append(ts)
            self.cpu_pct.append(cpu)
            self.rss_mb.append(rss)
            self.disk_read_mb.append(max(dr, 0))
            self.disk_write_mb.append(max(dw, 0))

            time.sleep(self.interval)

    def start(self):
        counters = psutil.disk_io_counters()
        self._prev_disk_read  = counters.read_bytes
        self._prev_disk_write = counters.write_bytes
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2)

        # Normalise timestamps relative to start
        if self.timestamps:
            t0 = self.timestamps[0]
            ts = [t - t0 for t in self.timestamps]
        else:
            ts = []

        return {
            "timestamps":   ts,
            "cpu_pct":      self.cpu_pct,
            "rss_mb":       self.rss_mb,
            "disk_read_mb": self.disk_read_mb,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Output helpers
# ─────────────────────────────────────────────────────────────────────────────

def pretty_print_results(results: Dict[str, Dict]) -> None:
    """Print a formatted benchmark summary table to stdout."""
    header = f"\n{'─'*72}\n{'Tier':<30} {'img/s':>10} {'Epoch(s)':>10} {'Speedup':>9}\n{'─'*72}"
    print(header)

    baseline_tp = None
    for tier, metrics in results.items():
        tp = metrics.get("throughput", 0)
        if baseline_tp is None:
            baseline_tp = tp if tp > 0 else 1
        speedup = tp / baseline_tp if baseline_tp else 1.0
        et      = metrics.get("epoch_time", 0)
        print(f"  {tier:<28} {tp:>10,.0f} {et:>10.1f} {speedup:>9.2f}x")

    print(f"{'─'*72}\n")


def save_results_json(data: Dict, filename: str) -> str:
    """Persist a result dict to results/raw/<filename>.json with timestamp."""
    data["_timestamp"] = datetime.now().isoformat()
    path = os.path.join(RAW_DIR, filename if filename.endswith(".json") else filename + ".json")
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  ✓  Results saved → {path}")
    return path
