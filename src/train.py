"""
train.py — Common Training Loop for DataFuel
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Provides a reusable training loop that any tier can call.
The model backbone is FROZEN — only the FC head is updated.
This keeps compute constant across all tiers so measured wall-time
differences are attributable purely to the data pipeline.

Usage (standalone):
    python -m src.train --tier 0        # run Tier-0 training
    python -m src.train --tier 6 --epochs 5

Usage (programmatic):
    from src.train import train_one_epoch, full_training_run
"""

import sys
import os
import time
import argparse

import torch
import torch.nn as nn
from torch.optim import SGD
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import DEVICE, SEED, N_EPOCHS, BATCH_SIZE
from src.utils import seed_everything, get_model, save_results_json


# ─────────────────────────────────────────────────────────────────────────────
# Single-epoch training loop
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    loader: DataLoader,
    model: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str = DEVICE,
    max_batches: int = None,
) -> dict:
    """
    Train for one epoch. Returns epoch statistics dict.

    max_batches: cap epoch length (useful for quick benchmarks).
    """
    model.train()
    total_loss    = 0.0
    correct       = 0
    total_samples = 0
    n_batches     = 0

    load_time_total = 0.0
    fwd_time_total  = 0.0
    bwd_time_total  = 0.0

    t_epoch_start = time.perf_counter()
    it = iter(loader)

    while True:
        # ── Data loading ──────────────────────────────────────────────────
        t0 = time.perf_counter()
        try:
            data, target = next(it)
        except StopIteration:
            break
        t1 = time.perf_counter()
        load_time_total += (t1 - t0)

        data, target = data.to(device), target.to(device)

        # ── Forward pass ──────────────────────────────────────────────────
        t2 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        outputs = model(data)
        loss    = criterion(outputs, target)
        t3 = time.perf_counter()
        fwd_time_total += (t3 - t2)

        # ── Backward pass ─────────────────────────────────────────────────
        loss.backward()
        optimizer.step()
        t4 = time.perf_counter()
        bwd_time_total += (t4 - t3)

        # Accumulate stats
        total_loss    += loss.item() * data.size(0)
        preds          = outputs.argmax(dim=1)
        correct       += (preds == target).sum().item()
        total_samples += data.size(0)
        n_batches     += 1

        if max_batches and n_batches >= max_batches:
            break

    epoch_time = time.perf_counter() - t_epoch_start
    avg_loss   = total_loss / max(total_samples, 1)
    accuracy   = 100.0 * correct / max(total_samples, 1)
    throughput = total_samples / epoch_time if epoch_time > 0 else 0

    # Time budget breakdown
    load_pct = 100 * load_time_total / epoch_time if epoch_time > 0 else 0
    fwd_pct  = 100 * fwd_time_total  / epoch_time if epoch_time > 0 else 0
    bwd_pct  = 100 * bwd_time_total  / epoch_time if epoch_time > 0 else 0

    return {
        "epoch_time":    round(epoch_time, 3),
        "throughput":    round(throughput, 2),
        "avg_loss":      round(avg_loss, 4),
        "accuracy":      round(accuracy, 2),
        "n_batches":     n_batches,
        "total_samples": total_samples,
        "load_pct":      round(load_pct, 1),
        "fwd_pct":       round(fwd_pct, 1),
        "bwd_pct":       round(bwd_pct, 1),
        "load_time_s":   round(load_time_total, 3),
        "fwd_time_s":    round(fwd_time_total, 3),
        "bwd_time_s":    round(bwd_time_total, 3),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Multi-epoch training run
# ─────────────────────────────────────────────────────────────────────────────

def full_training_run(
    loader: DataLoader,
    tier_name: str,
    n_epochs: int = N_EPOCHS,
    max_batches_per_epoch: int = None,
    device: str = DEVICE,
) -> dict:
    """
    Run full training for n_epochs. Returns aggregated statistics.

    The model is freshly initialised each call so comparisons are fair.
    """
    seed_everything(SEED)
    model     = get_model(device)
    criterion = nn.CrossEntropyLoss()

    # Only the FC head has requires_grad=True
    optimizer = SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.01, momentum=0.9, weight_decay=1e-4,
    )

    all_epochs = []
    print(f"\n  {'─'*55}")
    print(f"  Training: {tier_name}")
    print(f"  Epochs: {n_epochs}  |  Device: {device}  |  Backbone: FROZEN")
    print(f"  {'─'*55}")
    print(f"  {'Epoch':>6} {'Time(s)':>9} {'img/s':>9} {'Loss':>8} "
          f"{'Acc%':>7} {'Load%':>7} {'Fwd%':>7}")

    for epoch in range(1, n_epochs + 1):
        stats = train_one_epoch(
            loader, model, criterion, optimizer,
            device=device, max_batches=max_batches_per_epoch,
        )
        all_epochs.append(stats)

        print(f"  {epoch:>6} {stats['epoch_time']:>9.2f} "
              f"{stats['throughput']:>9,.0f} {stats['avg_loss']:>8.4f} "
              f"{stats['accuracy']:>7.2f} {stats['load_pct']:>6.1f}% "
              f"{stats['fwd_pct']:>6.1f}%")

    # Aggregate stats (use last-epoch as "steady state")
    steady = all_epochs[-1]
    summary = {
        "tier":            tier_name,
        "n_epochs":        n_epochs,
        "epochs":          all_epochs,
        "steady_throughput": steady["throughput"],
        "steady_epoch_time": steady["epoch_time"],
        "steady_load_pct":   steady["load_pct"],
        "steady_fwd_pct":    steady["fwd_pct"],
        "avg_throughput":    round(
            sum(e["throughput"] for e in all_epochs) / len(all_epochs), 2
        ),
    }

    print(f"\n  Steady-state: {steady['throughput']:,.0f} img/s | "
          f"load={steady['load_pct']}% | fwd={steady['fwd_pct']}% | "
          f"bwd={steady['bwd_pct']}%")
    print(f"  {'─'*55}")

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Standalone entry-point
# ─────────────────────────────────────────────────────────────────────────────

def _get_loader_for_tier(tier: int) -> DataLoader:
    """Factory: return the DataLoader for the requested tier number."""
    if tier == 0:
        from src.baseline_loader import build_loader
    elif tier == 1:
        from src.parallel_loader import build_loader
        def build_loader():  # noqa
            from src.parallel_loader import build_loader as _bl
            return _bl(N_OPTIMAL_WORKERS)
    elif tier == 2:
        from src.prefetch_loader import build_loader
    elif tier == 3:
        from src.pinned_loader import build_loader
    elif tier == 4:
        from src.cache_dataset import build_loader
    elif tier == 5:
        from src.benchmark_formats import LMDBDataset, _build_loader
        def build_loader():  # noqa
            from src.utils import get_transforms
            return _build_loader(LMDBDataset(transform=get_transforms()))
    elif tier == 6:
        from src.combined_loader import build_loader
    else:
        raise ValueError(f"Unknown tier: {tier}")

    from src.config import N_OPTIMAL_WORKERS
    if tier == 1:
        from src.parallel_loader import build_loader as _bl
        return _bl(N_OPTIMAL_WORKERS)
    return build_loader()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DataFuel training loop")
    parser.add_argument("--tier",   type=int, default=0, help="Pipeline tier (0-6)")
    parser.add_argument("--epochs", type=int, default=N_EPOCHS, help="Number of epochs")
    parser.add_argument("--batches", type=int, default=None,
                        help="Max batches per epoch (None = full dataset)")
    args = parser.parse_args()

    seed_everything(SEED)
    loader = _get_loader_for_tier(args.tier)
    result = full_training_run(
        loader,
        tier_name=f"Tier {args.tier}",
        n_epochs=args.epochs,
        max_batches_per_epoch=args.batches,
    )
    save_results_json(result, f"train_tier{args.tier}")
