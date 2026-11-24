"""
run_all.py — Master Benchmark Orchestrator
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Runs all six pipeline tiers sequentially, collects metrics, and
triggers plot generation.  This is the single entry-point for the
complete capstone benchmark suite.

Output files:
  results/raw/all_tiers.json        — consolidated benchmark results
  results/plots/01_waterfall.png    — cumulative speedup bar chart
  results/plots/02_workers_tp.png   — Amdahl's Law throughput curve
  results/plots/03_workers_epoch.png— workers vs epoch time
  results/plots/04_cold_warm.png    — cold vs warm epoch comparison
  results/plots/05_formats.png      — storage format comparison
  results/plots/06_sysmon.png       — CPU/memory/disk timeline
  results/plots/07_time_budget.png  — before/after time budget pie charts

Usage:
    python -m benchmark.run_all                    # full run (all tiers)
    python -m benchmark.run_all --tiers 0 6        # specific tiers only
    python -m benchmark.run_all --batches 50       # quick mode (fewer batches)
    python -m benchmark.run_all --no-plots         # skip plot generation
    python -m benchmark.run_all --profile          # also run profiler
"""

import sys
import os
import json
import time
import argparse
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import SEED, RAW_DIR, RESULTS_DIR, DEVICE
from src.utils import seed_everything, pretty_print_results, save_results_json


# ─────────────────────────────────────────────────────────────────────────────
# Tier runners (lazy imports to allow partial runs)
# ─────────────────────────────────────────────────────────────────────────────

def _run_tier(tier_num: int, n_batches: int, baseline_tp: float = None):
    """Dispatch to the correct tier module and return metrics dict."""

    if tier_num == 0:
        from src.baseline_loader import run
        return run(n_batches=n_batches, run_profiler=False)

    elif tier_num == 1:
        from src.parallel_loader import run
        return run(n_batches=n_batches)

    elif tier_num == 2:
        from src.prefetch_loader import run
        return run(n_batches=n_batches, baseline_throughput=baseline_tp)

    elif tier_num == 3:
        from src.pinned_loader import run
        return run(n_batches=n_batches, baseline_throughput=baseline_tp)

    elif tier_num == 4:
        from src.cache_dataset import run
        return run(n_batches=n_batches, baseline_throughput=baseline_tp)

    elif tier_num == 5:
        from src.benchmark_formats import run
        return run(n_batches=n_batches)

    elif tier_num == 6:
        from src.combined_loader import run
        return run(n_batches=n_batches, baseline_throughput=baseline_tp)

    else:
        raise ValueError(f"Unknown tier: {tier_num}")


# ─────────────────────────────────────────────────────────────────────────────
# Result extraction helpers
# ─────────────────────────────────────────────────────────────────────────────

def _extract_tp(result: dict, tier_num: int) -> float:
    """Extract the headline throughput (img/s) from a tier result."""
    if tier_num == 1:
        # Tier 1 returns a worker_results dict
        worker_res = result.get("worker_results", {})
        best_n     = result.get("optimal_workers", max(worker_res, default=0))
        return worker_res.get(best_n, {}).get("throughput", 0)
    elif tier_num == 5:
        # Tier 5 returns format comparison
        fmt_results = result.get("results", {})
        best_fmt    = result.get("best_format", "LMDB")
        return fmt_results.get(best_fmt, {}).get("throughput", 0)
    else:
        return result.get("throughput", 0)


def _extract_epoch_time(result: dict, tier_num: int) -> float:
    """Extract headline epoch time from a tier result."""
    if tier_num == 1:
        worker_res = result.get("worker_results", {})
        best_n     = result.get("optimal_workers", max(worker_res, default=0))
        return worker_res.get(best_n, {}).get("epoch_time", 0)
    elif tier_num == 5:
        fmt_results = result.get("results", {})
        best_fmt    = result.get("best_format", "LMDB")
        return fmt_results.get(best_fmt, {}).get("elapsed_s", 0)
    else:
        return result.get("epoch_time", 0)


# ─────────────────────────────────────────────────────────────────────────────
# Main benchmark orchestrator
# ─────────────────────────────────────────────────────────────────────────────

TIER_LABELS = {
    0: "Tier 0 — Baseline",
    1: "Tier 1 — Multi-Worker",
    2: "Tier 2 — Prefetch",
    3: "Tier 3 — Pinned Memory",
    4: "Tier 4 — Dataset Cache",
    5: "Tier 5 — Binary Format",
    6: "Tier 6 — Combined",
}


def run_benchmark(
    tiers: list = None,
    n_batches: int = 100,
    generate_plots: bool = True,
    run_profiler: bool = False,
) -> dict:
    """
    Execute the full benchmark suite and return consolidated results.

    Args:
        tiers          : list of tier numbers to run (default: 0-6)
        n_batches      : batches per timing measurement
        generate_plots : call visualise/plots.py after benchmarks
        run_profiler   : also run profile_baseline and profile_optimised
    """
    if tiers is None:
        tiers = [0, 1, 2, 3, 4, 5, 6]

    seed_everything(SEED)

    print("\n" + "█"*62)
    print("  DataFuel — CIFAR-100 Data Pipeline Benchmark Suite")
    print("  IITB Executive PGD — HPC Capstone (Term 3)")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("█"*62)
    print(f"\n  Tiers to run : {tiers}")
    print(f"  Batches/tier : {n_batches}")

    all_results      = {}
    tier_summary     = {}   # label → {throughput, epoch_time, speedup}
    baseline_tp      = None
    total_start      = time.perf_counter()

    for tier_num in tiers:
        label = TIER_LABELS.get(tier_num, f"Tier {tier_num}")
        print(f"\n{'='*62}")
        print(f"  Running {label} ...")

        try:
            t_tier_start = time.perf_counter()
            result       = _run_tier(tier_num, n_batches, baseline_tp)
            t_tier       = time.perf_counter() - t_tier_start

            tp = _extract_tp(result, tier_num)
            et = _extract_epoch_time(result, tier_num)

            if tier_num == 0 and baseline_tp is None:
                baseline_tp = tp if tp > 0 else 1

            speedup = tp / baseline_tp if baseline_tp else 1.0

            all_results[tier_num] = result
            tier_summary[label]   = {
                "throughput": tp,
                "epoch_time": et,
                "speedup":    round(speedup, 3),
            }

            print(f"\n  ✓  {label}: {tp:,.0f} img/s | "
                  f"{et:.1f}s | {speedup:.2f}x | "
                  f"[{t_tier:.0f}s elapsed]")

        except Exception as e:
            print(f"\n  ✗  {label} FAILED: {e}")
            import traceback
            traceback.print_exc()
            all_results[tier_num] = {"error": str(e)}

    total_time = time.perf_counter() - total_start

    # ── Print summary table ────────────────────────────────────────────────
    print("\n" + "█"*62)
    print("  BENCHMARK SUMMARY")
    print("█"*62)
    pretty_print_results(tier_summary)

    # Print speedup table
    print(f"\n  {'Tier':<30} {'img/s':>10} {'Speedup':>9} {'Epoch(s)':>10}")
    print("  " + "─"*55)
    for label, m in tier_summary.items():
        bar = "▓" * min(int(m["speedup"] * 5), 20)
        print(f"  {label:<30} {m['throughput']:>10,.0f} "
              f"{m['speedup']:>8.2f}x {m['epoch_time']:>10.1f}  {bar}")

    print(f"\n  Total benchmark time: {total_time/60:.1f} min")

    # ── HPC-3 Analysis: MFU, Roofline, Step-time breakdown ────────────────
    hpc3_results = {}
    if 0 in tiers and 6 in tiers:
        print(f"\n{'='*62}")
        print("  HPC-3 ANALYSIS: MFU / Roofline / Step-Time Breakdown")
        print(f"{'='*62}")
        try:
            from src.mfu_metrics import run_mfu_sweep
            from src.roofline import run_roofline_analysis
            from src.distributed_sim import run_step_breakdown_sweep
            from src.utils import get_model, get_transforms
            from src.baseline_loader import build_loader as build_t0
            from src.combined_loader import build_loader as build_t6

            _model = get_model(DEVICE)
            _tier_loaders = {
                "Tier 0 — Baseline": build_t0(),
                "Tier 6 — Combined": build_t6(),
            }

            # Suggestion 3: MFU/HFU per tier
            print("\n  [HPC-3] Computing MFU/HFU ...")
            mfu_results = run_mfu_sweep(
                _tier_loaders, _model,
                n_batches=min(n_batches, 30),
                device=DEVICE,
            )
            hpc3_results["mfu_analysis"] = mfu_results

            # Suggestion 1: Roofline model
            print("\n  [HPC-3] Running Roofline analysis ...")
            roofline_results = run_roofline_analysis(
                _tier_loaders, _model,
                n_batches=min(n_batches, 30),
                device=DEVICE,
            )
            hpc3_results["roofline"] = roofline_results

            # Suggestion 2: Step-time breakdown with simulated All-Reduce
            print("\n  [HPC-3] Running step-time breakdown ...")
            step_results = run_step_breakdown_sweep(
                _tier_loaders,
                n_batches=min(n_batches, 30),
                n_simulated_workers=4,
                device=DEVICE,
            )
            hpc3_results["step_breakdown"] = step_results

        except Exception as e:
            print(f"\n  ⚠  HPC-3 analysis failed: {e}")
            import traceback
            traceback.print_exc()

    # ── Save consolidated results ──────────────────────────────────────────
    raw_results_dict = {str(k): v for k, v in all_results.items()}
    raw_results_dict.update(hpc3_results)   # merge HPC-3 analysis into raw_results

    consolidated = {
        "meta": {
            "dataset":     "CIFAR-100",
            "n_batches":   n_batches,
            "batch_size":  64,
            "timestamp":   datetime.now().isoformat(),
            "total_time_s": round(total_time, 1),
        },
        "summary":    tier_summary,
        "raw_results": raw_results_dict,
    }
    save_results_json(consolidated, "all_tiers")

    # ── Generate plots ─────────────────────────────────────────────────────
    if generate_plots:
        print("\n  Generating visualisations ...")
        try:
            from visualise.plots import generate_all_plots
            generate_all_plots(consolidated)
        except Exception as e:
            print(f"  ⚠  Plot generation failed: {e}")
            print("     Run:  python -m visualise.plots  separately after fixing.")

    # ── Optional profiling ─────────────────────────────────────────────────
    if run_profiler and 0 in tiers:
        print("\n  Running baseline profiler ...")
        from profiling.profile_baseline import (
            run_cprofile, run_torch_profiler, run_psutil_profile
        )
        run_cprofile(n_batches=30)
        run_torch_profiler(n_batches=30)

    if run_profiler and 6 in tiers:
        print("\n  Running optimised profiler ...")
        from profiling.profile_optimised import run_torch_profiler_opt
        run_torch_profiler_opt(n_batches=30)

    print("\n" + "█"*62)
    print("  ALL DONE")
    print(f"  Results → results/raw/all_tiers.json")
    print(f"  Plots   → results/plots/")
    print("█"*62 + "\n")

    return consolidated


# ─────────────────────────────────────────────────────────────────────────────
# Entry-point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="DataFuel — CIFAR-100 Pipeline Benchmark Suite"
    )
    parser.add_argument(
        "--tiers", nargs="+", type=int, default=None,
        metavar="N",
        help="Tier numbers to run (default: 0 1 2 3 4 5 6)"
    )
    parser.add_argument(
        "--batches", type=int, default=100,
        help="Number of batches per timing measurement (default: 100)"
    )
    parser.add_argument(
        "--no-plots", action="store_true",
        help="Skip plot generation"
    )
    parser.add_argument(
        "--profile", action="store_true",
        help="Also run torch.profiler / cProfile passes"
    )
    args = parser.parse_args()

    run_benchmark(
        tiers=args.tiers,
        n_batches=args.batches,
        generate_plots=not args.no_plots,
        run_profiler=args.profile,
    )
