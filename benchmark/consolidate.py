"""
consolidate.py — Merge existing per-tier JSON results into all_tiers.json
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Use this after a partial/timed-out run to stitch together all individual
tier result files and regenerate all 11 plots without re-running benchmarks.

Usage:
    python -m benchmark.consolidate
    python -m benchmark.consolidate --no-plots
"""

import sys
import os
import json
import argparse
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import RAW_DIR, PLOTS_DIR, SEED, DEVICE
from src.utils import save_results_json

TIER_FILES = {
    0: "tier0_baseline.json",
    1: "tier1_parallel.json",
    2: "tier2_prefetch.json",
    3: "tier3_pinned.json",
    4: "tier4_cache.json",
    5: "tier5_formats.json",
    6: "tier6_combined.json",
}

TIER_LABELS = {
    0: "Tier 0 — Baseline",
    1: "Tier 1 — Multi-Worker",
    2: "Tier 2 — Prefetch",
    3: "Tier 3 — Pinned Memory",
    4: "Tier 4 — Dataset Cache",
    5: "Tier 5 — Binary Format",
    6: "Tier 6 — Combined",
}


def _extract_tp(d: dict, tier_num: int) -> float:
    if tier_num == 1:
        wr = d.get("worker_results", {})
        return max((v.get("throughput", 0) for v in wr.values()), default=0)
    elif tier_num == 5:
        results = d.get("results", {})
        return max((v.get("throughput", 0) for v in results.values()), default=0)
    return d.get("throughput", 0)


def _extract_epoch_time(d: dict, tier_num: int) -> float:
    if tier_num == 1:
        wr = d.get("worker_results", {})
        best = max(wr, key=lambda k: wr[k].get("throughput", 0), default=None)
        return wr[best].get("epoch_time", 0) if best else 0
    elif tier_num == 5:
        results = d.get("results", {})
        best = max(results, key=lambda k: results[k].get("throughput", 0), default=None)
        return results[best].get("elapsed_s", 0) if best else 0
    return d.get("epoch_time", 0)


def consolidate(generate_plots: bool = True):
    print("\n" + "█" * 60)
    print("  DataFuel — Consolidating Per-Tier Results")
    print("█" * 60)

    all_results = {}
    tier_summary = {}
    baseline_tp = None
    found_tiers = []

    for tier_num, fname in TIER_FILES.items():
        path = os.path.join(RAW_DIR, fname)
        if not os.path.exists(path):
            print(f"  ✗  Tier {tier_num}: {fname} not found — skipping")
            continue
        with open(path) as f:
            d = json.load(f)
        tp = _extract_tp(d, tier_num)
        et = _extract_epoch_time(d, tier_num)
        if tier_num == 0 and baseline_tp is None:
            baseline_tp = tp if tp > 0 else 1
        speedup = tp / baseline_tp if baseline_tp else 1.0
        label = TIER_LABELS[tier_num]
        all_results[tier_num] = d
        tier_summary[label] = {
            "throughput": tp,
            "epoch_time": et,
            "speedup": round(speedup, 3),
        }
        found_tiers.append(tier_num)
        print(f"  ✓  Tier {tier_num}: {tp:>8,.0f} img/s  {speedup:.2f}x  ({fname})")

    # Load existing HPC-3 analysis from all_tiers.json if present
    hpc3_keys = {}
    existing_all = os.path.join(RAW_DIR, "all_tiers.json")
    if os.path.exists(existing_all):
        with open(existing_all) as f:
            existing = json.load(f)
        for k in ("mfu_analysis", "roofline", "step_breakdown"):
            if k in existing.get("raw_results", {}):
                hpc3_keys[k] = existing["raw_results"][k]
                print(f"  ✓  HPC-3 '{k}' loaded from previous all_tiers.json")

    # Print summary table
    print(f"\n  {'─'*58}")
    print(f"  {'Tier':<30} {'img/s':>10} {'Speedup':>9} {'Epoch(s)':>10}")
    print(f"  {'─'*58}")
    for label, m in tier_summary.items():
        bar = "▓" * min(int(m["speedup"] * 5), 20)
        print(f"  {label:<30} {m['throughput']:>10,.0f} "
              f"{m['speedup']:>8.2f}x {m['epoch_time']:>10.1f}  {bar}")
    print(f"  {'─'*58}")

    # Build consolidated JSON
    raw_results_dict = {str(k): v for k, v in all_results.items()}
    raw_results_dict.update(hpc3_keys)

    consolidated = {
        "meta": {
            "dataset": "CIFAR-100",
            "n_batches": "varies",
            "batch_size": 64,
            "timestamp": datetime.now().isoformat(),
            "tiers_included": found_tiers,
            "consolidation": True,
        },
        "summary": tier_summary,
        "raw_results": raw_results_dict,
    }
    save_results_json(consolidated, "all_tiers")

    if generate_plots:
        print("\n  Generating all 11 plots from consolidated data ...")
        try:
            from visualise.plots import generate_all_plots
            generate_all_plots(consolidated)
        except Exception as e:
            print(f"  ⚠  Plot generation error: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "█" * 60)
    print(f"  Done. Tiers consolidated: {found_tiers}")
    print(f"  Results → results/raw/all_tiers.json")
    print(f"  Plots   → results/plots/ (11 PNG files)")
    print("█" * 60 + "\n")
    return consolidated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Consolidate per-tier results")
    parser.add_argument("--no-plots", action="store_true", help="Skip plot generation")
    args = parser.parse_args()
    consolidate(generate_plots=not args.no_plots)
