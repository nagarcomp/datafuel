"""
system_monitor.py — Continuous System Resource Monitor
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Records CPU %, memory RSS, and disk I/O rate throughout a full
training run and saves the time-series to CSV for plotting.

Can be run standalone (monitors any foreground process) or
imported as SystemMonitor from src/utils.py.

Usage:
    python -m profiling.system_monitor --tier 0 --batches 200
    python -m profiling.system_monitor --tier 6 --batches 200
"""

import sys
import os
import csv
import time
import argparse
import threading

import psutil
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import DEVICE, RESULTS_DIR, SEED
from src.utils import seed_everything, get_model


# ─────────────────────────────────────────────────────────────────────────────
# Standalone resource logger
# ─────────────────────────────────────────────────────────────────────────────

class ResourceLogger:
    """
    Background thread that samples psutil counters every `interval` seconds
    and writes rows to a CSV file for post-run plotting.
    """

    def __init__(self, csv_path: str, interval: float = 0.5):
        self.csv_path  = csv_path
        self.interval  = interval
        self._proc     = psutil.Process()
        self._stop     = threading.Event()
        self._thread   = None

        self._disk_read_prev  = psutil.disk_io_counters().read_bytes
        self._disk_write_prev = psutil.disk_io_counters().write_bytes
        self._t0              = None

    def start(self):
        self._t0      = time.perf_counter()
        self._thread  = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    def _run(self):
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time_s", "cpu_pct", "rss_mb",
                             "disk_read_mb_s", "disk_write_mb_s",
                             "net_sent_mb_s", "net_recv_mb_s"])

            while not self._stop.is_set():
                ts = time.perf_counter() - self._t0

                cpu = psutil.cpu_percent(interval=None)
                rss = self._proc.memory_info().rss / 1_048_576

                d_now = psutil.disk_io_counters()
                dr = max(0, d_now.read_bytes  - self._disk_read_prev)  / 1_048_576
                dw = max(0, d_now.write_bytes - self._disk_write_prev) / 1_048_576
                self._disk_read_prev  = d_now.read_bytes
                self._disk_write_prev = d_now.write_bytes

                try:
                    net_now = psutil.net_io_counters()
                    ns = getattr(net_now, "bytes_sent", 0) / 1_048_576
                    nr = getattr(net_now, "bytes_recv", 0) / 1_048_576
                except Exception:
                    ns = nr = 0

                writer.writerow([
                    round(ts, 3), cpu, round(rss, 1),
                    round(dr, 3), round(dw, 3),
                    round(ns, 3), round(nr, 3),
                ])
                f.flush()

                time.sleep(self.interval)


# ─────────────────────────────────────────────────────────────────────────────
# Monitored training run
# ─────────────────────────────────────────────────────────────────────────────

def monitored_run(tier: int, n_batches: int = 200) -> None:
    """
    Run a data-loading loop for the specified tier while logging resources.

    Args:
        tier     : 0 (baseline) or 6 (combined); other tiers work too
        n_batches: total batches to run during monitoring
    """
    from src.config import BATCH_SIZE

    if tier == 0:
        from src.baseline_loader import build_loader
        tier_name = "Tier-0 Baseline"
    elif tier == 6:
        from src.combined_loader import build_loader
        tier_name = "Tier-6 Combined"
    else:
        from src.parallel_loader import build_loader as _bl
        from src.config import N_OPTIMAL_WORKERS
        def build_loader():
            return _bl(N_OPTIMAL_WORKERS)
        tier_name = f"Tier-{tier}"

    csv_path = os.path.join(RESULTS_DIR, f"sysmon_tier{tier}.csv")

    print(f"\n  Monitoring {tier_name} for {n_batches} batches ...")
    print(f"  Output: {csv_path}")

    seed_everything(SEED)
    loader = build_loader()
    model  = get_model(DEVICE)

    logger = ResourceLogger(csv_path, interval=0.5).start()

    t0     = time.perf_counter()
    total  = 0
    with torch.no_grad():
        for i, (data, _) in enumerate(loader):
            _ = model(data.to(DEVICE))
            total += data.size(0)
            if i >= n_batches:
                break

    elapsed = time.perf_counter() - t0
    logger.stop()

    tp = total / elapsed
    print(f"\n  ✓  Done. Throughput: {tp:,.0f} img/s over {elapsed:.1f}s")
    print(f"  ✓  Resource log → {csv_path}")
    print(f"     Use notebooks/analysis.ipynb to plot the timeline.")


# ─────────────────────────────────────────────────────────────────────────────
# Entry-point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="System monitor for DataFuel")
    parser.add_argument("--tier",    type=int, default=0,
                        help="Pipeline tier to monitor (0=baseline, 6=combined)")
    parser.add_argument("--batches", type=int, default=200,
                        help="Number of batches to run during monitoring")
    args = parser.parse_args()

    monitored_run(tier=args.tier, n_batches=args.batches)
