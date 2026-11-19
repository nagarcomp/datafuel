#!/usr/bin/env bash
# setup.sh — One-command local setup for DataFuel
# Usage:  bash setup.sh
# ─────────────────────────────────────────────────

set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo ""
echo "╔══════════════════════════════════════════════╗"
echo "║   DataFuel — CIFAR-100 Pipeline Benchmark    ║"
echo "║   IITB HPC Capstone — Local Setup            ║"
echo "╚══════════════════════════════════════════════╝"
echo ""

# ── Python check ──────────────────────────────────
PYTHON=$(command -v python3 || command -v python)
if [ -z "$PYTHON" ]; then
  echo "✗  Python not found. Install Python 3.10+ and retry."
  exit 1
fi
PY_VERSION=$($PYTHON -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "  Python: $PYTHON ($PY_VERSION)"

# ── Virtual environment ───────────────────────────
if [ ! -d ".venv" ]; then
  echo "  Creating virtual environment (.venv) ..."
  $PYTHON -m venv .venv
fi

# Activate
source .venv/bin/activate 2>/dev/null || . .venv/bin/activate
echo "  Virtual env: $(which python)"

# ── Install dependencies ──────────────────────────
echo ""
echo "  Installing dependencies (requirements.txt) ..."
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt
echo "  ✓  Dependencies installed"

# ── Create directories ────────────────────────────
mkdir -p data results/raw results/plots
echo "  ✓  Output directories ready"

# ── Quick smoke test ──────────────────────────────
echo ""
echo "  Running smoke test (import check) ..."
python -c "
import torch, torchvision, numpy, h5py, lmdb, psutil, matplotlib, seaborn
print('  ✓  All libraries importable')
print(f'  PyTorch: {torch.__version__}')
print(f'  Device:  {\"cuda\" if torch.cuda.is_available() else \"cpu (GPU not detected)\"}')
"

echo ""
echo "╔══════════════════════════════════════════════╗"
echo "║   Setup complete! Next steps:                ║"
echo "║                                              ║"
echo "║   Full benchmark (all tiers, ~20-40 min):   ║"
echo "║     python -m benchmark.run_all              ║"
echo "║                                              ║"
echo "║   Quick test (Tier 0 + 6, ~5-10 min):       ║"
echo "║     python -m benchmark.run_all --tiers 0 6 ║"
echo "║                                              ║"
echo "║   Single tier:                               ║"
echo "║     python -m src.baseline_loader            ║"
echo "╚══════════════════════════════════════════════╝"
echo ""
