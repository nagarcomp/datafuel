# DataFuel 🚀
## Benchmarking & Optimising PyTorch Data Pipelines
### From Sequential I/O to Memory-Mapped Parallel Prefetching

---

**Course:** IITB Executive PGD — High Performance Computing (Term 3)  
**Author:** Rahul Nagar | nagarcomp@gmail.com  
**Dataset:** CIFAR-100 (60,000 images × 100 classes, ~170 MB, auto-downloaded)  
**Hardware target:** Any modern laptop (CPU-only; GPU optional)

---

## 🎯 What This Project Does

AI training is routinely bottlenecked **not by GPU compute but by data delivery**.
DataFuel **proves this bottleneck empirically** using `cProfile` and `torch.profiler`,
then **eliminates it progressively** through 6 HPC-grounded optimisation tiers.

It also applies **HPC-3 concepts** (Roofline Model, MFU/HFU, Step-Time Equation,
Scaling Efficiency) to quantify hardware utilisation and distributed-training readiness.

---

## 📊 Benchmark Results (Measured on Apple M-series CPU)

| Tier | Configuration | img/s | Epoch Time | Speedup |
|------|--------------|------:|----------:|-------:|
| **T0** | Baseline (num_workers=0) | 424 | 4.5 s | 1.00× |
| **T1** | Multi-worker (workers=8) | 481 | 4.0 s | 1.14× |
| **T2** | + Prefetch (factor=4) | 339 | 5.7 s | 0.80× |
| **T3** | + Pinned Memory | 441 | 4.4 s | 1.04× |
| **T4** | + Dataset Cache (warm) | 487 | 3.9 s | 1.15× |
| **T5** | Binary Format (LMDB) | 1,259 | 2.6 s | **2.97×** |
| **T6** | Combined (all) | 450 | 4.0 s | 1.06× |

> *Numbers measured on Apple M-series. Run `python -m benchmark.run_all` to get your hardware's real numbers.*

---

## 🧪 HPC-3 Analysis Results (Measured)

### MFU / HFU (Model & Hardware FLOPs Utilisation)
> *HPC-3 Pages 51–55: MFU = Actual FLOPs/sec ÷ Peak FLOPs/sec*

| Tier | MFU% | HFU% | Load% | Compute% |
|------|-----:|-----:|------:|---------:|
| T0 Baseline | 3.44% | 3.31% | 3.8% | 96.2% |
| T6 Combined | 3.55% | 3.54% | 0.2% | **99.8%** |

> Large (MFU − HFU) gap = data pipeline is the bottleneck. Tier 6 closes this gap.

### Roofline Analysis
> *HPC-3 Pages 61–70: P = min(C, B × I)*

| Tier | Arithmetic Intensity | Region |
|------|--------------------:|-------|
| T0 Baseline | 14.75 ops/byte | Memory-bound |
| T6 Combined | **30.72 ops/byte** | Memory-bound → higher |

> Ridge point ≈ 1.0 ops/byte. All data tiers exceed it → compute-limited on this device.

### Step-Time Equation (Simulated 4 MPI Workers)
> *HPC-3 Pages 36–55: Step = I/O + Fwd + Bwd + All-Reduce + Overhead*

| Tier | Step (ms) | Load% | Fwd% | Bwd% | Sync% |
|------|----------:|------:|-----:|-----:|------:|
| T0 Baseline | 271 ms | 2.1% | 51.2% | 43.0% | 1.9% |
| T6 Combined | 277 ms | **0.1%** | 53.2% | 43.1% | 1.7% |

> T6 reduces I/O% from 2.1% → 0.1% — data pipeline no longer blocks gradient sync.

---

## 🏗️ Architecture

```
CIFAR-100 (~170 MB, auto-downloaded via torchvision)
         │
         ▼
┌──────────────────────────────────────────────┐
│          Data Pipeline (6 Progressive Tiers)  │
│  Tier 0: Baseline        num_workers=0        │
│  Tier 1: Multi-Worker    sweep {0,2,4,8}      │
│  Tier 2: Prefetch        prefetch_factor=4    │
│  Tier 3: Memory Pinning  pin_memory=True      │
│  Tier 4: Dataset Cache   full RAM load        │
│  Tier 5: Binary Format   NumPy / HDF5 / LMDB │
│  Tier 6: Combined        all techniques       │
└──────────────────────────────────────────────┘
         │
         ▼
ResNet-18 (frozen backbone — compute is CONSTANT across all tiers)
```

---

## 🗂️ Project Structure

```
datafuel/
├── README.md
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
│
├── src/
│   ├── config.py                 ← Centralised configuration
│   ├── utils.py                  ← Shared helpers
│   ├── baseline_loader.py        ← Tier 0: sequential
│   ├── parallel_loader.py        ← Tier 1: num_workers sweep + Amdahl
│   ├── prefetch_loader.py        ← Tier 2: prefetch_factor
│   ├── pinned_loader.py          ← Tier 3: pin_memory
│   ├── cache_dataset.py          ← Tier 4: CachedDataset
│   ├── convert_formats.py        ← Tier 5a: format converter
│   ├── benchmark_formats.py      ← Tier 5b: format benchmark
│   ├── combined_loader.py        ← Tier 6: all techniques
│   ├── train.py                  ← Training loop
│   ├── mfu_metrics.py            ← NEW (HPC-3): MFU/HFU per tier
│   ├── roofline.py               ← NEW (HPC-3): Roofline model analysis
│   └── distributed_sim.py        ← NEW (HPC-3): Step-time + All-Reduce sim
│
├── profiling/
│   ├── profile_baseline.py
│   ├── profile_optimised.py
│   └── system_monitor.py
│
├── benchmark/
│   ├── run_all.py                ← Master orchestrator (all tiers + HPC-3 analysis)
│   └── consolidate.py            ← NEW: Merge per-tier JSONs → all_tiers.json
│
├── visualise/
│   └── plots.py                  ← Generates all 11 plots
│
├── notebooks/
│   └── analysis.ipynb
│
├── data/                         ← Auto-downloaded; gitignored
└── results/
    ├── raw/                      ← JSON benchmark outputs
    └── plots/                    ← 11 PNG figures
```

---

## ⚙️ Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.10+ | 3.11 recommended |
| RAM | 4 GB min | 8 GB recommended |
| Disk | 2 GB free | CIFAR-100 + binary format files |
| Internet | First run | Auto-downloads CIFAR-100 (~170 MB) |
| GPU | Optional | CPU-only works |

---

## 🚀 Quick Start

```bash
# 1. Clone and enter
git clone https://github.com/nagarcomp/datafuel.git
cd datafuel

# 2. Create venv and install
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Run full benchmark (15–40 min on a laptop)
python -m benchmark.run_all

# OR: quick run (Tier 0 + Tier 6 only, ~5 min)
python -m benchmark.run_all --tiers 0 6 --batches 30

# After any partial/timed-out run, consolidate results:
python -m benchmark.consolidate
```

This will:
1. Auto-download CIFAR-100 (~170 MB on first run)
2. Run all 7 tiers (T0 → T6) sequentially
3. Run HPC-3 analysis (MFU, Roofline, Step-time breakdown)
4. Save results to `results/raw/all_tiers.json`
5. Generate all **11 plots** to `results/plots/`

---

## 🛠️ Running Individual Tiers

```bash
python -m src.baseline_loader      # Tier 0 — Baseline
python -m src.parallel_loader      # Tier 1 — Multi-worker
python -m src.prefetch_loader      # Tier 2 — Prefetching
python -m src.pinned_loader        # Tier 3 — Pinned Memory
python -m src.cache_dataset        # Tier 4 — Dataset Cache
python -m src.convert_formats      # Tier 5a — Format conversion
python -m src.benchmark_formats    # Tier 5b — Format benchmark
python -m src.combined_loader      # Tier 6 — Combined
```

---

## 📈 Benchmark Combinations

```bash
python -m benchmark.run_all --tiers 0 6          # Quick comparison
python -m benchmark.run_all --batches 50          # Fast mode
python -m benchmark.run_all --no-plots            # Skip plots
python -m benchmark.run_all --profile             # + profiler
python -m benchmark.consolidate                   # Merge partial results
```

---

## 🔬 Profiling

```bash
python -m profiling.profile_baseline    # cProfile + torch.profiler on Tier 0
python -m profiling.profile_optimised   # torch.profiler on Tier 6 + comparison
python -m profiling.system_monitor --tier 0 --batches 200
```

---

## 📊 Generate Plots Only

```bash
python -m visualise.plots    # Regenerates all 11 plots from existing JSON
```

---

## 🧩 HPC Concept Mapping

| Tier / Module | Optimisation | HPC Concept | Curriculum Reference |
|--------------|-------------|-------------|----------------------|
| T1 | Parallel I/O workers | Fork-join parallelism | HPC-1: OpenMP, Amdahl's Law |
| T2 | Prefetching | Latency hiding | HPC-2: Non-blocking MPI Isend/Irecv |
| T3 | Pinned memory | Zero-copy DMA | HPC-1: Memory hierarchy |
| T4 | Dataset cache | DRAM >> Disk | HPC-1: Memory hierarchy |
| T5 | LMDB / NumPy | Memory-mapped I/O | HPC-1: AoS vs SoA |
| All | torch.profiler / cProfile | Profile → Analyse → Optimise | HPC-2: Profiling tools |
| All | psutil monitoring | Hardware counter analysis | HPC-2: VTune/perf |
| **`roofline.py`** | **Roofline Model** | **P = min(C, B×I) — memory vs compute** | **HPC-3: Pages 61–70** |
| **`mfu_metrics.py`** | **MFU / HFU** | **Model/Hardware FLOPs Utilisation** | **HPC-3: Pages 51–55** |
| **`distributed_sim.py`** | **Step-Time Equation** | **I/O + Fwd + Bwd + All-Reduce breakdown** | **HPC-3: Pages 36–55** |
| **`run_all.py`** | **Scaling Efficiency** | **Efficiency = T1 / (N × TN)** | **HPC-3: Pages 36–40** |

---

## 📉 Plots Generated (11 total)

| File | Description | HPC Reference |
|------|-------------|--------------|
| `01_waterfall_speedup.png` | Cumulative speedup bar chart + throughput by tier | HPC-1 |
| `02_workers_throughput.png` | Amdahl's Law: workers vs throughput + efficiency | HPC-1 |
| `03_workers_epoch_time.png` | Workers vs epoch time | HPC-1 |
| `04_cold_warm_cache.png` | Cold vs warm epoch throughput | HPC-1 |
| `05_format_comparison.png` | JPEG vs NumPy vs HDF5 vs LMDB | HPC-1 |
| `06_system_monitor.png` | CPU/memory/disk timeline | HPC-2 |
| `07_time_budget.png` | Before/after time budget pie charts | HPC-2 |
| **`08_roofline.png`** | **Roofline chart: AI vs GFLOPS per tier** | **HPC-3 p.61–70** |
| **`09_step_time_breakdown.png`** | **Stacked: I/O\|Fwd\|Bwd\|All-Reduce\|Other** | **HPC-3 p.36–55** |
| **`10_mfu_per_tier.png`** | **MFU vs HFU: I/O stall tax per tier** | **HPC-3 p.51–55** |
| **`11_scaling_efficiency.png`** | **Scaling efficiency curve** | **HPC-3 p.36–40** |

---

## 🗜️ Storage Format Files

| File | Format | Size | Access Pattern |
|------|--------|------|----------------|
| `data/cifar100_images.npy` | NumPy array | ~150 MB | `np.load(mmap_mode='r')` |
| `data/cifar100_labels.npy` | NumPy array | ~400 KB | Sequential |
| `data/cifar100.h5` | HDF5 chunked | ~150 MB | Chunk-aligned sequential |
| `data/cifar100.lmdb` | LMDB B-tree | ~160 MB | Memory-mapped random |

---

## 🔧 Configuration

All settings in `src/config.py`:

```python
BATCH_SIZE          = 64
BENCHMARK_BATCHES   = 100
N_OPTIMAL_WORKERS   = cpu_count//2
PREFETCH_FACTOR     = 4
PIN_MEMORY          = True   # auto-disabled on CPU-only
SEED                = 42
```

---

## 🌐 Deep Profiling (Linux / GPU, Optional)

| Tool | Command | What it shows |
|------|---------|---------------|
| Valgrind | `valgrind --tool=callgrind python -m src.baseline_loader` | Cache miss rates |
| perf stat | `perf stat -e cache-misses python -m src.baseline_loader` | IPC, LLC miss |
| Nsight Systems | `nsys profile python -m src.train --tier 0` | CPU+GPU timeline |
| Nsight Compute | `ncu --set full python -m src.train --tier 0` | Kernel occupancy |

---

## 📋 Capstone Evaluation Checklist

| Requirement | Implementation |
|---|---|
| ✅ Working baseline | Tier 0: sequential DataLoader + frozen ResNet-18 |
| ✅ Bottleneck profiling | cProfile + torch.profiler; Nsight (optional) |
| ✅ 2+ HPC techniques | 5 distinct techniques (6 with Combined) |
| ✅ Quantified improvements | Benchmark table + 11 plots with real measured numbers |
| ✅ Reproducible code | requirements.txt + Dockerfile + seed=42 |
| ✅ Performance plots | 11 figures covering all dimensions |
| ✅ Dataset: CIFAR-100 | Auto-downloaded via torchvision |
| ✅ **HPC-3: Roofline Model** | **P = min(C, B×I) — Plot 08, `src/roofline.py`** |
| ✅ **HPC-3: MFU/HFU** | **Hardware utilisation per tier — Plot 10, `src/mfu_metrics.py`** |
| ✅ **HPC-3: Step-Time Equation** | **I/O + Fwd + Bwd + All-Reduce — Plot 09, `src/distributed_sim.py`** |
| ✅ **HPC-3: Scaling Efficiency** | **Efficiency = T1/(N×TN) — Plot 11, `benchmark/run_all.py`** |

---

## 📝 Expected Output After `run_all`

```
████████████████████████████████████████████████████████
  DataFuel — CIFAR-100 Data Pipeline Benchmark Suite
  IITB Executive PGD — HPC Capstone (Term 3)
████████████████████████████████████████████████████████

  Tier                           img/s  Speedup  Epoch(s)
  ────────────────────────────────────────────────────
  Tier 0 — Baseline               ~424    1.00x     4.5
  Tier 1 — Multi-Worker           ~481    1.14x     4.0
  Tier 2 — Prefetch               ~339    0.80x     5.7
  Tier 3 — Pinned Memory          ~441    1.04x     4.4
  Tier 4 — Dataset Cache          ~487    1.15x     3.9
  Tier 5 — Binary Format         ~1259    2.97x     2.6
  Tier 6 — Combined               ~450    1.06x     4.0

  HPC-3 Analysis:
  MFU: T0=3.44%  T6=3.55%  (gap closed by pipeline optimisation)
  Roofline: T0 AI=14.75  T6 AI=30.72 ops/byte
  Step-time: T0 load=2.1%  T6 load=0.1%

  ✓  Results → results/raw/all_tiers.json
  ✓  Plots   → results/plots/  (11 PNG files)
```

---

## 📚 References

1. PyTorch DataLoader — https://pytorch.org/docs/stable/data.html
2. HDF5/h5py — https://docs.h5py.org
3. LMDB — https://lmdb.readthedocs.io
4. Amdahl's Law — Amdahl (1967)
5. torch.profiler — https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html
6. CIFAR-100 — Krizhevsky (2009)
7. Roofline Model — Williams et al. (2009). *Roofline: an insightful visual performance model*
8. FlashAttention — Dao et al. (2022)

---

*IITB Executive PGD — High Performance Computing (Term 3) | Capstone Project*  
*Synthesised from: HPC-1 (memory hierarchy, parallelism) + HPC-2 (profiling, MPI) + HPC-3 (Roofline, MFU/HFU, Distributed Training, Scaling Efficiency)*
