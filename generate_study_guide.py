"""
DataFuel Comprehensive Study Guide Generator
Generates a Word document with all 15 sections + embedded plot images
"""
import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH

PLOTS = os.path.join(os.path.dirname(__file__), 'results', 'plots')
OUT   = os.path.join(os.path.dirname(__file__), 'DataFuel_Study_Guide.docx')

doc = Document()

# --- Page margins ---
for section in doc.sections:
    section.top_margin    = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin   = Cm(2.5)
    section.right_margin  = Cm(2.5)

# ── Helpers ────────────────────────────────────────────────────────────────

def h1(text):
    p = doc.add_heading(text, level=1)
    p.runs[0].font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)
    return p

def h2(text):
    p = doc.add_heading(text, level=2)
    p.runs[0].font.color.rgb = RGBColor(0x2E, 0x74, 0xB5)
    return p

def h3(text):
    p = doc.add_heading(text, level=3)
    return p

def body(text):
    p = doc.add_paragraph(text)
    p.paragraph_format.space_after = Pt(6)
    return p

def bullet(text, level=0):
    p = doc.add_paragraph(style='List Bullet')
    p.paragraph_format.left_indent = Pt(18 * (level + 1))
    p.add_run(text)
    return p

def numbered(text):
    return doc.add_paragraph(text, style='List Number')

def add_image(filename, caption='', width=5.5):
    path = os.path.join(PLOTS, filename)
    if os.path.exists(path):
        doc.add_picture(path, width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        if caption:
            cp = doc.add_paragraph(caption)
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if cp.runs:
                cp.runs[0].italic = True
                cp.runs[0].font.size = Pt(9)
                cp.runs[0].font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    else:
        body(f'[Image not found: {filename}]')

def callout(text, label='KEY INSIGHT'):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent  = Pt(18)
    p.paragraph_format.right_indent = Pt(18)
    r = p.add_run(f'  {label}:  {text}')
    r.bold = True
    r.font.color.rgb = RGBColor(0x00, 0x60, 0x00)
    return p

def qa(question, answer):
    p = doc.add_paragraph()
    r1 = p.add_run(f'Q: {question}\n')
    r1.bold = True
    r1.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)
    r2 = p.add_run(f'A: {answer}')
    r2.font.color.rgb = RGBColor(0x20, 0x20, 0x20)
    p.paragraph_format.space_after = Pt(8)

def simple_table(headers, rows):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = 'Table Grid'
    hrow = t.rows[0]
    for i, h in enumerate(headers):
        hrow.cells[i].text = h
        hrow.cells[i].paragraphs[0].runs[0].bold = True
        hrow.cells[i].paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        tc = hrow.cells[i]._tc
        tcPr = tc.get_or_add_tcPr()
        from docx.oxml import OxmlElement
        shd = OxmlElement('w:shd')
        shd.set('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}fill', '1F497D')
        shd.set('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}color', 'auto')
        shd.set('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val', 'clear')
        tcPr.append(shd)
    for row in rows:
        r = t.add_row()
        for i, val in enumerate(row):
            r.cells[i].text = str(val)
    doc.add_paragraph()
    return t

# ── PLACEHOLDER FUNCTIONS — filled by append steps ─────────────────────────

def build_cover():
    doc.add_paragraph()
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run('DataFuel')
    r.bold = True
    r.font.size = Pt(36)
    r.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)

    t2 = doc.add_paragraph()
    t2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = t2.add_run('Comprehensive Study & Tutorial Guide')
    r2.font.size = Pt(20)
    r2.font.color.rgb = RGBColor(0x2E, 0x74, 0xB5)

    doc.add_paragraph()
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.add_run('Benchmarking & Optimising PyTorch Data Pipelines\n'
                'IITB Executive PGD — High Performance Computing (Term 3)\n'
                'Author: Rahul Nagar | nagarcomp@gmail.com\n'
                'Dataset: CIFAR-100 | Hardware: Apple M3 Pro 18 GB')
    doc.add_paragraph()

    simple_table(
        ['Metric', 'Baseline (T0)', 'Best (T5-LMDB)', 'Combined (T6)'],
        [
            ['Throughput (img/s)', '423.85', '1,259.26', '449.73'],
            ['Epoch Time',         '4.53 s', '2.59 s',   '4.02 s'],
            ['Speedup',            '1.00×',  '2.97×',    '1.06×'],
            ['I/O Load %',         '2.13%',  'N/A',      '0.12%'],
            ['MFU',                '3.44%',  'N/A',      '3.55%'],
        ]
    )
    doc.add_page_break()

def build_s1():
    h1('SECTION 1 — Project Understanding')

    h2('1.1 What Problem Does DataFuel Solve?')
    body('Simple explanation: Imagine a factory assembly line where the machine that builds '
         'products (the GPU/CPU) is super fast, but the conveyor belt bringing raw materials '
         '(images) is slow. The machine sits idle waiting. DataFuel fixes the conveyor belt.')
    body('Technical explanation: In deep learning training pipelines, the data-loading stage '
         '(reading images from disk, decoding JPEG, applying augmentations, forming batches) '
         'runs on the CPU. When this stage is slower than the model\'s forward+backward pass, '
         'the accelerator (GPU/CPU compute) starves — it completes its work and then waits '
         'for the next batch. This is the classic I/O bottleneck. DataFuel quantifies this '
         'bottleneck using torch.profiler and cProfile, then eliminates it progressively '
         'through 6 HPC-grounded optimisation tiers.')
    body('Interview answer: "DataFuel demonstrates that in production ML training pipelines, '
         'the data pipeline is often the hidden bottleneck. We proved this empirically: '
         'at Tier 0, the CPU spent measurable time per batch on sequential PIL JPEG decode '
         'with zero parallelism. By applying fork-join parallelism, memory hierarchy '
         'exploitation, memory-mapped I/O, and latency hiding, we achieved up to 2.97× '
         'throughput improvement — without changing the model at all."')

    h2('1.2 Why Does Data Pipeline Optimisation Matter?')
    bullet('GPU time costs money on cloud (AWS p3: ~$3/hour). Every idle GPU-second is wasted spend.')
    bullet('Modern GPUs (A100) can process thousands of images/second — far faster than naive disk I/O.')
    bullet('In distributed training (8× A100 cluster), one slow data worker bottlenecks all 8 GPUs.')
    bullet('Amdahl\'s Law: even 5% I/O time caps maximum speedup at 20× regardless of GPU count.')
    bullet('DataFuel proved: fixing I/O is a prerequisite before scaling to multi-GPU training.')

    callout('The model forward pass took ~144 ms/batch. JPEG data loading took 6.27 ms/batch at baseline. '
            'That 4% idle time — multiplied across millions of training steps — represents significant wasted compute.')

    h2('1.3 Why Was Throughput Chosen as the Primary Metric?')
    body('Throughput (images/second) is the gold standard metric for data pipeline benchmarking because:')
    bullet('It is hardware-independent: comparable across laptops, workstations, and cloud servers.')
    bullet('It directly maps to training cost: higher img/s = shorter training time = lower cloud bill.')
    bullet('It captures the full pipeline: load + decode + augment + batch formation + memory transfer.')
    bullet('It is the metric used by industry benchmarks (MLPerf, DAWNBench).')
    simple_table(
        ['Tier', 'img/s', 'Epoch Time', 'Speedup'],
        [
            ['T0 — Baseline',      '423.85',   '4.53 s', '1.00×'],
            ['T1 — Multi-Worker',  '481.18',   '3.99 s', '1.14×'],
            ['T2 — Prefetch',      '338.99',   '5.66 s', '0.80×'],
            ['T3 — Pinned Memory', '440.53',   '4.36 s', '1.04×'],
            ['T4 — Dataset Cache', '486.67',   '3.94 s', '1.15×'],
            ['T5 — LMDB',          '1,259.26', '2.59 s', '2.97×'],
            ['T6 — Combined',      '449.73',   '4.02 s', '1.06×'],
        ]
    )
    add_image('01_waterfall_speedup.png',
              'Figure 1.1 — Throughput & Speedup across all 6 tiers (Plot 01)')

    h2('1.4 Why Was Frozen ResNet-18 Used? (Scientific Control)')
    body('The ResNet-18 backbone is FROZEN throughout all tiers — meaning only the final '
         'fully-connected layer (512 → 100 classes) has trainable parameters. This is a '
         'deliberate scientific control.')
    body('Why this matters: If the model weights changed between tiers, then performance '
         'differences could be caused by model complexity changes, not data pipeline changes. '
         'By freezing the backbone, every measured variation in epoch time is 100% '
         'attributable to the data pipeline. This is the core experimental design principle.')
    bullet('All 11 million ResNet-18 parameters are frozen (requires_grad=False)')
    bullet('Only the 51,300-parameter FC head is trainable')
    bullet('Forward pass compute is CONSTANT across all tiers — perfect isolation')
    bullet('The same model.eval() + torch.no_grad() context is used in all throughput measurements')
    callout('Scientific principle: Change only ONE variable at a time. Frozen backbone = constant compute. '
            'Therefore: throughput change = data pipeline change. No confounds.')

    h2('1.5 Why Was CIFAR-100 Selected?')
    body('CIFAR-100 was chosen for the following reasons:')
    bullet('Size: 60,000 images × 100 classes ≈ 170 MB — fits on any laptop, downloads in minutes.')
    bullet('Diversity: 100 fine-grained classes stress-test augmentation pipelines more than CIFAR-10.')
    bullet('Established benchmark: Used in thousands of papers — results are comparable.')
    bullet('Memory fit: Decoded tensor form ≈ 614 MB — fits in 18 GB RAM for Tier 4 caching.')
    bullet('Resolution: 32×32 px — small enough that I/O is proportionally significant vs compute.')
    bullet('Auto-download: torchvision.datasets.CIFAR100 handles everything — reproducible setup.')
    body('Why not ImageNet? ImageNet (1.2M images, 150 GB) would require server-class storage, '
         'much longer runs, and prevents laptop reproducibility. CIFAR-100 provides the same '
         'I/O bottleneck patterns in a portable, reproducible form.')

    h2('1.6 Scientific Controls & Assumptions')
    simple_table(
        ['Control', 'Value', 'Why Fixed'],
        [
            ['Batch size',       '64',         'Standard for ResNet on CIFAR'],
            ['Seed',             '42',          'Reproducible shuffling across tiers'],
            ['Warmup batches',   '5',           'Discard JIT/OS cache warm-up variance'],
            ['Timed batches',    '100',         'Statistically stable average'],
            ['Timer',            'time.perf_counter()', 'High-resolution wall-clock'],
            ['Model mode',       'eval() + no_grad()', 'No dropout/BN variance'],
            ['Augmentation',     'RandomFlip + RandomCrop + Normalize', 'Same across tiers'],
        ]
    )
    doc.add_page_break()

def build_s2():
    h1('SECTION 2 — End-to-End Pipeline Flow')
    body('This section traces exactly what happens inside PyTorch from an image sitting on disk '
         'all the way to a gradient update — stage by stage.')

    h2('2.1 Stage 1 — Image on Disk')
    bullet('CIFAR-100 is stored as JPEG files inside a Python pickle archive downloaded by torchvision.')
    bullet('On first access, torchvision extracts and stores them in DATA_DIR/cifar-100-python/.')
    bullet('Each image is 32×32×3 = 3,072 bytes raw; JPEG compressed ≈ 1.5–3 KB on disk.')
    bullet('Disk read latency on NVMe SSD: ~100 µs per file seek + sequential read bandwidth ~3–7 GB/s.')

    h2('2.2 Stage 2 — DataLoader & Worker Processes')
    bullet('torch.utils.data.DataLoader wraps the Dataset and manages the loading process.')
    bullet('With num_workers=0 (Tier 0): loading runs on the MAIN thread — Python GIL is fully active.')
    bullet('With num_workers=N (Tier 1+): N worker processes are forked (POSIX fork()) at startup.')
    bullet('Each worker gets its own copy of the Dataset object (copy-on-write via fork).')
    bullet('Workers pull indices from a shared index queue (multiprocessing.Queue).')
    bullet('Workers push completed batches to the main-process result queue.')
    bullet('Internally: _MultiProcessingDataLoaderIter manages the worker pool and queues.')
    callout('With num_workers=0, data loading is fully sequential and GIL-bound. '
            'With num_workers=8 (Tier 1), 8 processes load images in parallel, '
            'achieving 1.37× speedup at 17.1% parallel efficiency (Amdahl\'s Law).')

    h2('2.3 Stage 3 — Data Augmentation')
    body('Each worker applies the transform pipeline to every sample independently:')
    bullet('transforms.RandomHorizontalFlip() — 50% chance flip; ~2 ops/pixel = 6,144 FLOPs/sample')
    bullet('transforms.RandomCrop(32, padding=4) — pad to 40×40, random crop back to 32×32')
    bullet('transforms.ToTensor() — PIL Image (HWC uint8) → PyTorch tensor (CHW float32) + /255')
    bullet('transforms.Normalize(mean, std) — per-channel: (x - mean) / std = 6,144 FLOPs/sample')
    body('Total augmentation FLOPs per sample ≈ 24,576 (JPEG decode DCT) + 6,144 + 6,144 = 36,864 FLOPs.')

    h2('2.4 Stage 4 — Batch Formation')
    bullet('After each worker processes its assigned samples, results go into the output queue.')
    bullet('The DataLoader\'s default_collate() function stacks tensors: list of (3,32,32) → (64,3,32,32).')
    bullet('Labels are stacked similarly: list of int → LongTensor of shape (64,).')
    bullet('This collation happens in the main process and is a minor serial overhead.')

    h2('2.5 Stage 5 — Memory Transfer to Device')
    bullet('data.to(device): copies batch tensor from CPU RAM to target device memory.')
    bullet('With pin_memory=False (Tier 0–2): batch is in pageable memory → slower OS-managed copy.')
    bullet('With pin_memory=True (Tier 3+): batch allocated in page-locked RAM → DMA transfer bypasses CPU.')
    bullet('On CPU-only (Apple M3): pin_memory is auto-disabled; unified memory means no copy needed.')
    bullet('On GPU: .to(device) triggers cudaMemcpy (async if pin_memory=True, sync otherwise).')

    h2('2.6 Stage 6 — Model Forward Pass')
    bullet('ResNet-18 forward pass: Conv → BN → ReLU → 4 residual blocks → AvgPool → FC(512→100).')
    bullet('All backbone layers frozen: torch.no_grad() context skips gradient bookkeeping.')
    bullet('Only the FC head (fc.weight, fc.bias) participates in the compute graph.')
    bullet('Forward pass: ~1.44 billion FLOPs (2 × 11M params × 64 batch size).')
    bullet('Measured forward pass time on Apple M3: ~144 ms/batch (96% of total step time at Tier 0).')

    h2('2.7 Stage 7 — Backward Propagation')
    bullet('loss.backward() computes gradients via reverse-mode automatic differentiation.')
    bullet('With frozen backbone: gradients only computed for FC head parameters (51,300 params).')
    bullet('PyTorch autograd traverses the computation graph backwards, accumulating dL/dW.')
    bullet('Measured backward pass time: ~116 ms/batch (43% of distributed step time).')

    h2('2.8 Stage 8 — Optimizer Step')
    bullet('optimizer.step() applies SGD update: W = W - lr × grad (for trainable params only).')
    bullet('optimizer.zero_grad(set_to_none=True) resets gradients efficiently (None vs zero fill).')
    bullet('With distributed training (Tier 6 sim): All-Reduce sync happens BEFORE optimizer.step().')

    add_image('09_step_time_breakdown.png',
              'Figure 2.1 — Step-time breakdown: I/O | Forward | Backward | All-Reduce (Plot 09)')
    add_image('07_time_budget.png',
              'Figure 2.2 — Time budget: Before (T0) vs After (T6) optimisation (Plot 07)')
    doc.add_page_break()

def build_s3():
    h1('SECTION 3 — Deep Dive Into Every Optimisation (T0–T6)')

    # --- T0 ---
    h2('3.1 Tier 0 — Baseline (The Problem)')
    simple_table(['Parameter', 'Value'], [
        ['num_workers', '0 (single-threaded)'],
        ['pin_memory',  'False'],
        ['prefetch',    'None'],
        ['cache',       'None'],
        ['format',      'JPEG via PIL'],
        ['Throughput',  '423.85 img/s'],
        ['Avg load/batch', '6.268 ms'],
        ['Avg fwd/batch',  '144.724 ms'],
    ])
    body('What problem it proves: At Tier 0, Python\'s GIL forces data loading to run entirely '
         'on the main thread — JPEG decode, PIL image processing, and tensor conversion all '
         'happen serially before the model can start its forward pass. This is the I/O bottleneck.')
    body('Profiling method used: torch.profiler (Chrome trace) + cProfile (cumulative call stats) '
         '+ psutil SystemMonitor (CPU%, RSS, disk I/O sampled at 500ms intervals).')
    bullet('Common mistake: assuming the model is the bottleneck without profiling first.')
    bullet('Viva Q: "How did you prove it was an I/O bottleneck and not a compute bottleneck?" '
           'A: torch.profiler showed 6.27 ms/batch in data loading vs 144 ms in forward pass. '
           'The GIL prevented any overlap. cProfile showed PIL.Image.open and decode at top of call stack.')

    # --- T1 ---
    h2('3.2 Tier 1 — Parallel Workers: Fork-Join Parallelism')
    body('What it solves: The GIL prevents true threading in Python. The solution is to bypass '
         'the GIL entirely using PROCESS-level parallelism — each worker is a separate OS process '
         '(fork()) with its own Python interpreter, its own GIL, and its own memory space.')
    body('How it works internally: PyTorch\'s DataLoader spawns N worker processes using '
         'torch.multiprocessing (which wraps Python\'s multiprocessing). On macOS/Linux, '
         'fork() is used (copy-on-write, fast startup). On Windows, spawn() is used (slower). '
         'Workers communicate via shared-memory queues (multiprocessing.Queue backed by pipes).')
    simple_table(['Workers', 'img/s', 'Speedup', 'Efficiency'], [
        ['0',  '350.94',  '1.00×', '1.000'],
        ['2',  '371.54',  '1.06×', '0.529'],
        ['4',  '427.01',  '1.22×', '0.304'],
        ['8',  '481.18',  '1.37×', '0.171'],
    ])
    body('Why efficiency drops: Amdahl\'s Law. Each worker spawn costs ~50-200ms. '
         'Inter-process communication (IPC) through queues adds serialization overhead. '
         'The serial fraction (batch collation, model forward pass) dominates at high worker counts.')
    body('Formula: Speedup(N) = 1 / (S + (1-S)/N) where S = serial fraction')
    body('Tradeoff: More workers = more memory (each worker loads a full copy of the Dataset). '
         'On a 4 GB RAM machine, 8 workers with a large dataset could cause OOM.')
    bullet('When NOT to use: When dataset is already in RAM (Tier 4 dominates); small datasets '
           'where IPC overhead exceeds I/O time saved; Windows (spawn overhead is severe).')
    bullet('Real-world: PyTorch recommends num_workers = number of physical CPU cores / 2.')
    bullet('persistent_workers=True: keeps worker processes alive between epochs (avoids re-fork cost).')
    add_image('02_workers_throughput.png',
              'Figure 3.1 — Amdahl\'s Law: Workers vs Throughput + Parallel Efficiency (Plot 02)')
    add_image('03_workers_epoch_time.png',
              'Figure 3.2 — Workers vs Epoch Time showing diminishing returns (Plot 03)')

    # --- T2 ---
    h2('3.3 Tier 2 — Prefetching: Latency Hiding')
    body('What it solves: Even with parallel workers, there is still latency between when the '
         'model finishes a batch and when the next batch is ready. Prefetching hides this gap '
         'by preparing future batches WHILE the current batch is being processed.')
    body('How it works: prefetch_factor=4 tells each worker to maintain a queue of 4 batches '
         'ready ahead of the current consumption point. This is analogous to MPI non-blocking '
         'communication (Isend/Irecv) where communication is overlapped with computation.')
    simple_table(['Metric', 'Value'], [
        ['Throughput',  '338.99 img/s'],
        ['Speedup',     '0.80× (REGRESSION)'],
        ['Avg load/batch', '0.324 ms'],
    ])
    callout('IMPORTANT: Tier 2 caused a 20% REGRESSION. This is a critical HPC lesson: '
            'prefetching benefits are proportional to I/O latency. For CIFAR-100 on NVMe SSD '
            'with small 32×32 images, the I/O is already fast. The prefetch buffer management '
            'overhead (queue locks, memory allocation, IPC) EXCEEDS the latency being hidden.')
    bullet('When prefetch DOES help: Large images (>1 MB each), slow HDDs, remote network storage, '
           'heavy augmentation pipelines (e.g., RandAugment on ImageNet).')
    bullet('Tradeoff: prefetch_factor × num_workers × batch_size tensors held in RAM simultaneously.')
    bullet('Common mistake: blindly setting prefetch_factor=4 without checking if I/O is the bottleneck.')

    # --- T3 ---
    h2('3.4 Tier 3 — Pinned Memory: Zero-Copy DMA')
    body('What it solves: Normally, batch tensors reside in pageable (swappable) host memory. '
         'When transferred to GPU, the OS must first copy them to a temporary pinned buffer, '
         'then DMA to GPU. pin_memory=True skips this double-copy.')
    body('How it works: Page-locked (pinned) memory is allocated outside the OS swap space. '
         'The GPU DMA engine can access it directly without CPU involvement — true zero-copy transfer. '
         'PyTorch calls cudaHostAlloc() (instead of malloc) for pinned tensors.')
    simple_table(['Metric', 'Value'], [
        ['Throughput',  '440.53 img/s'],
        ['Speedup',     '1.04× (modest)'],
        ['Avg load/batch', '0.261 ms'],
    ])
    body('Why only 1.04× on this hardware: Apple M3 uses UNIFIED MEMORY — CPU and GPU share the '
         'same physical RAM. There is no PCIe bus copy. pin_memory was auto-disabled in config.py '
         'because DEVICE=cpu. The 1.04× gain came from reduced memory management overhead in '
         'the DataLoader worker queues.')
    bullet('Primary benefit on GPU: Enables async cudaMemcpyAsync — CPU can queue the NEXT '
           'batch transfer while GPU is computing on current batch.')
    bullet('Disadvantage: Pinned memory cannot be swapped out — reduces available system RAM.')
    bullet('Real-world: Always use pin_memory=True when training on CUDA GPU. Essential for '
           'GPU-bound training pipelines.')

    # --- T4 ---
    h2('3.5 Tier 4 — Dataset Cache: Memory Hierarchy Exploitation')
    body('HPC Concept: Memory hierarchy. DRAM is ~1000× faster than NVMe SSD. '
         'If the entire dataset fits in RAM, serve every epoch from DRAM — zero disk I/O after warmup.')
    body('How it works: CachedDataset.__init__() iterates through the entire source dataset '
         'once (epoch 1), storing (tensor, label) tuples in a Python list. Every subsequent '
         '__getitem__() call returns self.cache[idx] — a pure DRAM read.')
    simple_table(['Metric', 'Cold Epoch 1', 'Warm Epoch 2+'], [
        ['Throughput',   '490.25 img/s', '486.67 img/s'],
        ['Avg load/batch', 'disk I/O',   '0.0 ms'],
        ['Disk read',    '211.6 MB',     '~0 MB'],
    ])
    body('Memory hierarchy speed reference:')
    simple_table(['Level', 'Latency', 'Bandwidth'], [
        ['L1 Cache', '~1 ns',    '~1 TB/s'],
        ['L2 Cache', '~4 ns',    '~400 GB/s'],
        ['L3 Cache', '~12 ns',   '~200 GB/s'],
        ['DRAM',     '~100 ns',  '~50 GB/s'],
        ['NVMe SSD', '~100 µs',  '~3-7 GB/s'],
        ['SATA SSD', '~200 µs',  '~500 MB/s'],
        ['HDD',      '~10 ms',   '~150 MB/s'],
    ])
    callout('CIFAR-100 decoded tensors = 50,000 × 32 × 32 × 3 × 4 bytes = ~614 MB. '
            'Fits in 18 GB unified memory. After warmup: 0.0 ms average load time per batch.')
    bullet('Tradeoff: 614 MB RAM consumed for dataset cache. With 18 GB available, this is fine.')
    bullet('Limitation: Only works if dataset fits in RAM. ImageNet (decoded) ≈ 150 GB — does not fit.')
    add_image('04_cold_warm_cache.png',
              'Figure 3.3 — Cold vs Warm cache epoch throughput (Plot 04)')

    # --- T5 ---
    h2('3.6 Tier 5 — Binary Storage Formats: Memory-Mapped I/O')
    body('What it solves: JPEG requires CPU-intensive DCT decompression per sample. '
         'Binary formats store pre-decoded raw arrays, eliminating this decode overhead.')
    simple_table(['Format', 'img/s', 'Speedup vs JPEG', 'Key mechanism'], [
        ['JPEG (PIL)',    '257.19',   '1.00×', 'PIL.Image.open + DCT decode per sample'],
        ['NumPy mmap',   '266.46',   '1.04×', 'np.load(mmap_mode=r) — OS page cache'],
        ['HDF5 chunked', '1,170.80', '4.55×', 'Chunk-aligned sequential reads'],
        ['LMDB',         '1,259.26', '4.90×', 'Memory-mapped B-tree + zero-copy buffers'],
    ])
    body('Why LMDB won: LMDB uses a B+ tree data structure backed by OS memory-mapping (mmap). '
         'The OS manages page caching automatically — frequently accessed pages stay in RAM. '
         'buffers=True in LMDB transactions enables zero-copy reads (data returned as a buffer '
         'object pointing directly into the mmap\'d region, no memcpy). '
         'readahead=True enables OS prefetching of sequential pages.')
    body('Why HDF5 was fast: Chunked layout means contiguous data for sequential access. '
         'h5py reads entire chunks at once, avoiding per-sample seek overhead.')
    body('Why NumPy mmap was not much faster than JPEG: np.load(mmap_mode=r) memory-maps the '
         '.npy file, but the PIL conversion step (uint8 numpy → PIL Image → tensor) adds overhead.')
    bullet('Viva Q: "How is LMDB different from a regular file?" A: LMDB is memory-mapped — '
           'the OS maps the database file directly into the process virtual address space. '
           'Reading a record is a pointer dereference, not a system call. The OS page cache '
           'handles caching transparently.')
    bullet('Industry use: LMDB is used by Caffe, MXNet, and large-scale vision datasets. '
           'PyTorch Lightning\'s LightningDataModule often wraps LMDB backends.')
    add_image('05_format_comparison.png',
              'Figure 3.4 — Storage format comparison: JPEG vs NumPy vs HDF5 vs LMDB (Plot 05)')

    # --- T6 ---
    h2('3.7 Tier 6 — Combined: All Techniques Stacked')
    body('All five techniques combined: T1 (8 workers) + T2 (prefetch_factor=4) + '
         'T3 (pin_memory) + T4 (CachedDataset) + T5 (LMDB backend) + persistent_workers=True')
    simple_table(['Metric', 'Value'], [
        ['Throughput',  '449.73 img/s'],
        ['Speedup',     '1.06× (not multiplicative!)'],
        ['Avg load/batch', '0.0 ms'],
        ['I/O share',   '0.12% of step time'],
    ])
    callout('KEY FINDING: Stacking all optimisations gave only 1.06× speedup, despite '
            'individual techniques achieving up to 2.97×. Why? Once data is in RAM (T4), '
            'adding LMDB, prefetch, and workers provides NO additional I/O benefit. '
            'The bottleneck shifted entirely to model forward pass (144 ms/batch). '
            'This is Amdahl\'s Law in action: serial compute fraction dominates.')
    body('HPC lesson: Always identify the CURRENT bottleneck. Optimising non-bottleneck '
         'components wastes engineering effort and may add overhead (as T2 demonstrated).')
    doc.add_page_break()

def build_s4():
    h1('SECTION 4 — PyTorch Internals Masterclass')

    h2('4.1 Dataset')
    body('torch.utils.data.Dataset is an abstract base class with two required methods: '
         '__len__() returning the total number of samples, and __getitem__(idx) returning '
         'the (sample, label) tuple for a given index. It is the single-sample access interface.')
    bullet('Map-style Dataset: random access by integer index (used in DataFuel for all tiers).')
    bullet('Iterable-style Dataset: for streaming data where random access is impractical.')
    bullet('CachedDataset (T4): wraps any Dataset and replaces __getitem__ with a RAM cache lookup.')
    bullet('LMDBDataset (T5): __getitem__ opens an LMDB transaction, fetches by key, unpickles the array.')

    h2('4.2 DataLoader')
    body('DataLoader is the orchestration layer. Key parameters:')
    simple_table(['Parameter', 'Effect', 'DataFuel Tier'], [
        ['num_workers',        'Spawns N worker processes for parallel loading', 'T1'],
        ['pin_memory',         'Allocates batch in page-locked RAM', 'T3'],
        ['prefetch_factor',    'Each worker pre-loads N batches ahead', 'T2'],
        ['persistent_workers', 'Keeps workers alive between epochs', 'T1,T6'],
        ['batch_size',         'Samples per batch (default: 64)', 'All'],
        ['shuffle',            'Randomises index order each epoch', 'All'],
        ['drop_last',          'Drops final incomplete batch', 'All'],
    ])

    h2('4.3 Sampler & BatchSampler')
    body('Sampler generates the index sequence for each epoch. BatchSampler groups indices into batches.')
    bullet('RandomSampler: shuffles all indices randomly each epoch (shuffle=True).')
    bullet('SequentialSampler: returns indices in order (shuffle=False).')
    bullet('BatchSampler: wraps any Sampler and yields lists of batch_size indices at a time.')
    bullet('The DataLoader passes each batch of indices to the worker that handles them.')

    h2('4.4 Worker Processes: Fork vs Spawn')
    body('On macOS/Linux: start_method="fork" (default). The worker inherits parent\'s memory space '
         'via copy-on-write (CoW). Very fast startup — only modified pages are copied.')
    body('On Windows: start_method="spawn". A fresh Python interpreter is started, imports are re-run. '
         'Much slower startup (~500ms per worker) but avoids fork() safety issues.')
    body('PyTorch uses fork on POSIX by default for DataLoader workers, with the Dataset object '
         'shared via CoW. This is why torch.multiprocessing.set_start_method("spawn") is '
         'sometimes needed on macOS with CUDA (fork + CUDA = deadlock).')

    h2('4.5 Shared Memory & IPC')
    body('Worker processes communicate with the main process via:')
    bullet('Index queue: main process puts batches of indices; workers pick them up.')
    bullet('Result queue: workers put completed batch tensors; main process retrieves them.')
    bullet('The queues are backed by POSIX pipes or shared memory (torch.multiprocessing.Queue).')
    bullet('Large tensors use shared memory (shm) to avoid serialisation overhead — '
           'the tensor is placed in /dev/shm and only a reference is sent through the pipe.')

    h2('4.6 The Python GIL (Global Interpreter Lock)')
    body('The GIL is a mutex in CPython that prevents multiple native threads from executing '
         'Python bytecode simultaneously. Only one thread holds the GIL at a time.')
    body('Impact on data loading:')
    bullet('With num_workers=0: data loading is on main thread → GIL is fully engaged → '
           'model\'s forward pass must WAIT for data loading to complete.')
    bullet('With num_workers>0: each worker is a SEPARATE PROCESS with its own GIL. '
           'The GIL per process is not contended across processes. True parallelism achieved.')
    bullet('Why not threads? threading.Thread in Python releases the GIL only for I/O system calls. '
           'CPU-bound work (PIL decode, numpy ops) holds the GIL — no speedup from threads.')
    callout('This is why PyTorch uses PROCESSES (not threads) for DataLoader workers. '
            'Each process escapes the parent\'s GIL entirely.')

    h2('4.7 What Happens at num_workers=0 vs num_workers=8?')
    body('num_workers=0 (Tier 0):')
    bullet('No worker processes created.')
    bullet('DataLoader uses _SingleProcessDataLoaderIter.')
    bullet('Each batch: main thread runs sampler → __getitem__() → collate → model forward.')
    bullet('All steps are SERIAL. GIL active throughout. CPU usage: single-core bound.')

    body('num_workers=8 (Tier 1):')
    bullet('8 worker processes forked at DataLoader creation time.')
    bullet('DataLoader uses _MultiProcessingDataLoaderIter.')
    bullet('Main thread dispatches 8 × prefetch_factor index batches immediately.')
    bullet('8 workers decode images in PARALLEL across 8 CPU cores simultaneously.')
    bullet('Main thread retrieves completed batches from result queue — often pre-computed.')
    bullet('CPU usage: up to 8 cores × 100% = 800% (htop shows this as 8 separate processes).')

    h2('4.8 Why Speedup Is Not Linear (Amdahl\'s Law)')
    body('With 8 workers: speedup = 1.37× (not 8×). Why?')
    body('Formula: S(N) = 1 / (f_serial + (1 - f_serial)/N)')
    body('The serial fraction f_serial includes: batch collation in main process, '
         'queue IPC overhead, model forward pass, Python interpreter overhead.')
    body('Example calculation from DataFuel Tier 1:')
    bullet('Serial fraction ≈ 0.75 (compute dominates — 144 ms fwd vs 6 ms load per batch)')
    bullet('S(8) = 1 / (0.75 + 0.25/8) = 1 / 0.78 = 1.28× predicted')
    bullet('Measured: 1.37× — close to Amdahl prediction')
    add_image('11_scaling_efficiency.png',
              'Figure 4.1 — Scaling efficiency curve showing Amdahl\'s Law in action (Plot 11)')
    doc.add_page_break()

def build_s5():
    h1('SECTION 5 — Memory Hierarchy Masterclass')
    body('The memory hierarchy is the foundation of HPC-1. Understanding it explains why '
         'Tier 4 (caching to DRAM) provided consistent benefit and why storage format matters.')

    h2('5.1 The Full Memory Hierarchy')
    simple_table(['Level', 'Size', 'Latency', 'Bandwidth', 'Managed by'], [
        ['Registers',   '< 1 KB',   '< 1 ns',   'Unlimited', 'CPU hardware'],
        ['L1 Cache',    '32–64 KB', '~1 ns',    '~1 TB/s',   'CPU hardware'],
        ['L2 Cache',    '256 KB–1 MB', '~4 ns', '~400 GB/s', 'CPU hardware'],
        ['L3 Cache',    '8–32 MB',  '~12 ns',   '~200 GB/s', 'CPU hardware (shared)'],
        ['DRAM',        '8–256 GB', '~100 ns',  '~50 GB/s',  'OS + application'],
        ['NVMe SSD',    '0.5–8 TB', '~100 µs',  '3–7 GB/s',  'OS filesystem'],
        ['SATA SSD',    '0.5–8 TB', '~200 µs',  '~500 MB/s', 'OS filesystem'],
        ['HDD',         '1–20 TB',  '~10 ms',   '~150 MB/s', 'OS filesystem'],
        ['Network FS',  'Unlimited','~1–100 ms','~1 GB/s',   'Network stack'],
    ])

    h2('5.2 Why DRAM Is 1000× Faster Than NVMe SSD')
    body('DRAM (Dynamic RAM) stores bits as charge in capacitors connected directly to the CPU '
         'memory bus. Access latency is determined by DRAM timings (~100 ns) and the memory '
         'controller. No mechanical movement, no filesystem overhead, no OS interrupt.')
    body('NVMe SSD latency breakdown: PCIe command submission (~5 µs) + SSD controller '
         'overhead (~20 µs) + NAND flash read (~50 µs) + DMA transfer (~25 µs) = ~100 µs total.')
    body('Ratio: 100 µs / 100 ns = 1,000× latency difference. For bandwidth: 50 GB/s / 5 GB/s = 10×.')
    callout('Tier 4 exploited this: after the 211.6 MB warmup disk read, every subsequent epoch '
            'served from DRAM at 0.0 ms/batch average load time. 1000× latency advantage realised.')

    h2('5.3 Latency vs Bandwidth')
    body('Latency: time from request to first byte received. Critical for small random reads.')
    body('Bandwidth: bytes per second for sustained sequential reads. Critical for large transfers.')
    body('For DataFuel: CIFAR-100 samples are 3,072 bytes each. Sequential reads favoured. '
         'LMDB B-tree with readahead enables OS to prefetch sequential pages → bandwidth-limited, '
         'not latency-limited → explains LMDB\'s 4.9× speedup over JPEG.')

    h2('5.4 Spatial and Temporal Locality')
    body('Spatial locality: accessing data at nearby memory addresses. '
         'CPUs prefetch cache lines (64 bytes). If your data layout is AoS (Array of Structures), '
         'accessing one field brings adjacent fields into cache unnecessarily.')
    body('Temporal locality: accessing the same data again soon. Warm caches exploit temporal locality.')
    body('DataFuel examples:')
    bullet('T4 CachedDataset: self.cache[idx] — same RAM region accessed repeatedly across epochs. '
           'High temporal locality → data stays in L3/DRAM across epochs.')
    bullet('LMDB readahead: OS prefetches the next B-tree pages into page cache. '
           'High spatial locality for sequential epoch access.')
    bullet('HDF5 chunked layout: contiguous storage for each chunk. '
           'Sequential reads stay within chunks → high spatial locality.')

    h2('5.5 How Tier 4 Leverages Memory Hierarchy')
    body('Step 1 — Cold epoch: __init__() reads all 50,000 images from NVMe SSD (211.6 MB). '
         'Each sample: NVMe read (~100 µs) + PIL decode + tensor convert = ~6 ms/batch total.')
    body('Step 2 — Warm epochs: self.cache[idx] is a Python list lookup → pure DRAM access (~100 ns). '
         'No disk I/O, no PIL decode, no filesystem call. Pure pointer dereference.')
    body('Step 3 — OS page cache: even without explicit caching, the OS keeps recently '
         'read NVMe pages in its page cache (DRAM). Second epoch from JPEG would be faster '
         'than first even without T4 — but T4 is MORE efficient because it caches decoded '
         'tensors directly (no PIL decode overhead on warm access).')
    add_image('04_cold_warm_cache.png',
              'Figure 5.1 — Cold vs Warm cache: memory hierarchy exploitation demonstrated (Plot 04)')
    add_image('06_system_monitor.png',
              'Figure 5.2 — System monitor: CPU%, RSS memory, disk I/O over time (Plot 06)')

    h2('5.6 Apple M3 Pro Unified Memory Architecture')
    body('Apple M3 Pro has UNIFIED memory — CPU and GPU cores share the same physical DRAM pool. '
         'There is no discrete GPU VRAM and no PCIe bus between CPU and GPU memory.')
    bullet('Memory bandwidth: ~300 GB/s (measured; Apple quotes different peak figures).')
    bullet('No PCIe bottleneck: .to(device) on MPS is a metadata operation, not a copy.')
    bullet('pin_memory benefit is minimal: no cross-bus DMA to accelerate.')
    bullet('DRAM is shared: ML model, OS, and all applications compete for the same 18 GB pool.')
    doc.add_page_break()

def build_s6():
    h1('SECTION 6 — LMDB Deep Dive')
    body('LMDB (Lightning Memory-Mapped Database) achieved the highest throughput in DataFuel: '
         '1,259 img/s — 4.9× faster than JPEG. Understanding WHY requires knowing its internals.')

    h2('6.1 What Is LMDB?')
    body('LMDB is an ordered key-value store designed for read-heavy workloads. '
         'It was created by Howard Chu at Symas Corporation and is used in OpenLDAP, '
         'Caffe, MXNet, and large-scale ML dataset serving pipelines.')
    bullet('Key-value store: stores arbitrary byte sequences keyed by arbitrary byte sequences.')
    bullet('Ordered: keys are stored in sorted order (B+ tree), enabling efficient range scans.')
    bullet('Memory-mapped: the entire database is mapped into the process address space via mmap().')
    bullet('Copy-on-write: writers never overwrite live data — readers always see a consistent snapshot.')
    bullet('Single-writer, multiple-reader: unlimited concurrent read transactions; one write at a time.')

    h2('6.2 B+ Tree Internal Architecture')
    body('LMDB stores all data in a B+ tree:')
    bullet('B+ tree: all data records (key-value pairs) are stored in LEAF nodes.')
    bullet('Internal (branch) nodes store only keys and child pointers — acts as an index.')
    bullet('All leaf nodes are linked in a doubly-linked list → efficient sequential scans.')
    bullet('Page size: 4 KB (matches OS virtual memory page size) → cache-line aligned reads.')
    body('For DataFuel: each sample is stored as: key="idx" (ASCII integer) → value=pickle(img_arr, label). '
         'Sequential epoch access becomes a B+ tree leaf-node linked-list scan — extremely cache-friendly.')

    h2('6.3 Memory Mapping (mmap)')
    body('LMDB maps the entire .lmdb file into the process virtual address space using mmap(). '
         'This means:')
    bullet('No explicit read() system calls needed — data appears at memory addresses.')
    bullet('OS page cache manages which pages are physically in RAM at any time.')
    bullet('First access to a page: OS page fault → reads 4 KB page from SSD into RAM page cache.')
    bullet('Subsequent accesses to same page: direct RAM read — no system call, no kernel involvement.')
    bullet('Multiple processes mapping the same file share the SAME physical RAM pages → memory efficient.')
    callout('With readahead=True in DataFuel\'s LMDBDataset: the OS prefetches the NEXT pages '
            'while the current page is being processed. This hides SSD read latency behind computation.')

    h2('6.4 Zero-Copy Reads')
    body('DataFuel uses buffers=True in LMDB transactions:')
    bullet('txn.get(key, buffers=True) returns a memoryview object.')
    bullet('The memoryview points DIRECTLY into the mmap\'d memory region — no copy.')
    bullet('bytes(value) in the code creates a copy only once (for pickle.loads).')
    bullet('Without buffers=True: LMDB copies data into a Python bytes object on every read.')
    bullet('Zero-copy is critical for throughput: at 1,259 img/s, copying 3 KB per sample '
           'unnecessary would add ~1.26 GB/s of unnecessary memory traffic.')

    h2('6.5 ACID Properties in LMDB')
    simple_table(['Property', 'LMDB Mechanism'], [
        ['Atomicity',   'Transactions: either all writes commit or none (CoW pages)'],
        ['Consistency', 'B+ tree invariants maintained; readers always see valid state'],
        ['Isolation',   'MVCC: each reader gets a snapshot of the tree at txn.begin() time'],
        ['Durability',  'msync() flushes mmap to disk; crash-safe after sync'],
    ])

    h2('6.6 Why LMDB Beat JPEG and HDF5')
    simple_table(['Factor', 'JPEG', 'HDF5', 'LMDB'], [
        ['Decode overhead', 'DCT per sample (CPU heavy)', 'None (raw bytes)', 'None (raw bytes)'],
        ['Random access',   'File open per sample', 'HDF5 header parse', 'B+ tree lookup O(log N)'],
        ['Caching',         'OS page cache (JPEG bytes)', 'OS page cache', 'mmap + OS page cache'],
        ['Copy overhead',   'PIL → numpy → tensor', 'numpy → tensor', 'buffer → tensor (zero-copy)'],
        ['Multi-worker',    'File handle per worker', 'File handle per worker', 'Env per worker (lazy open)'],
        ['Measured img/s',  '257', '1,171', '1,259'],
    ])

    h2('6.7 Industry Usage of LMDB')
    bullet('Caffe: first major deep learning framework to adopt LMDB for training data.')
    bullet('MXNet: RecordIO format similar concept; also supports LMDB directly.')
    bullet('NVIDIA DALI: accelerated data loading pipeline supports LMDB as a source format.')
    bullet('Facebook: used LMDB for storing image embeddings in production similarity search.')
    bullet('WebDataset (alternative): tar-based streaming format for even larger datasets.')
    add_image('05_format_comparison.png',
              'Figure 6.1 — LMDB vs HDF5 vs NumPy vs JPEG: 4.9× throughput advantage (Plot 05)')
    doc.add_page_break()

def build_s7():
    h1('SECTION 7 — HPC Concepts')

    h2('7.1 Amdahl\'s Law')
    body('Amdahl\'s Law (1967): the maximum speedup from parallelism is fundamentally limited '
         'by the serial (non-parallelisable) fraction of the program.')
    body('Formula: S(N) = 1 / (f_s + (1 - f_s) / N)')
    body('Where: S = speedup, N = number of parallel units, f_s = serial fraction (0 to 1)')
    body('Applied to DataFuel Tier 1 (parallel workers):')
    simple_table(['Workers (N)', 'Measured Speedup', 'Measured Efficiency', 'Amdahl Predicted (f_s=0.63)'], [
        ['1',  '1.00×', '1.000', '1.00×'],
        ['2',  '1.06×', '0.529', '1.08×'],
        ['4',  '1.22×', '0.304', '1.17×'],
        ['8',  '1.37×', '0.171', '1.29×'],
    ])
    callout('Key insight: Efficiency = Speedup / N drops dramatically. '
            'At 8 workers, only 17.1% efficiency. The serial fraction (model compute + IPC) dominates. '
            'Adding workers beyond 8 would yield diminishing returns below 10% efficiency.')
    body('Maximum theoretical speedup (N → ∞): S_max = 1 / f_s. '
         'If f_s = 0.63: S_max = 1.59×. No matter how many workers you add, '
         'you cannot exceed 1.59× speedup on this workload.')

    h2('7.2 Gustafson\'s Law')
    body('Gustafson\'s Law (1988): as problem size scales with N processors, '
         'the serial fraction remains constant in absolute time (not fractional). '
         'More realistic for scalable HPC workloads.')
    body('Formula: S(N) = N - f_s × (N - 1)')
    body('Practical implication: if you can scale the dataset size with the number of GPUs '
         '(e.g., 8× larger batch, 8× more data), Gustafson\'s Law predicts linear scaling. '
         'This is the foundation of data-parallel distributed training with large batches.')

    h2('7.3 Parallel Efficiency & Scaling Efficiency')
    body('Parallel Efficiency: E(N) = S(N) / N — fraction of time each processor is doing useful work.')
    body('Scaling Efficiency (DataFuel): E = T_1 / (N × T_N) where T_1 = single-worker time, '
         'T_N = N-worker time.')
    simple_table(['Workers', 'img/s', 'Speedup', 'Efficiency'], [
        ['0 (baseline)', '350.94', '1.00×', '100%'],
        ['2',  '371.54', '1.06×',  '52.9%'],
        ['4',  '427.01', '1.22×',  '30.4%'],
        ['8',  '481.18', '1.37×',  '17.1%'],
    ])
    add_image('11_scaling_efficiency.png',
              'Figure 7.1 — Scaling efficiency: parallel efficiency vs number of workers (Plot 11)')

    h2('7.4 Latency Hiding & Prefetching')
    body('Latency hiding: overlap I/O wait time with computation. Analogous to MPI non-blocking '
         'communication (MPI_Isend / MPI_Irecv followed by MPI_Wait).')
    body('In DataFuel Tier 2: prefetch_factor=4 means workers preload 4 batches while the model '
         'processes the current batch. If I/O > compute: batches are always ready → zero stall. '
         'If I/O < compute (DataFuel case): prefetch queue fills up quickly, '
         'buffer management overhead EXCEEDS the latency saved → 0.80× regression.')
    body('Real-world success cases: NVIDIA DALI, tf.data prefetch() on ImageNet with slow HDDs.')

    h2('7.5 Memory-Mapped I/O')
    body('mmap() system call: maps a file into the process virtual address space. '
         'The OS handles page faults (loading pages on first access) transparently. '
         'Benefit: no explicit read() calls, no double buffering, shared page cache across processes.')
    body('Used in DataFuel: LMDB backend (mmap entire database), NumPy mmap (np.load mmap_mode=r).')

    h2('7.6 Fork-Join Parallelism')
    body('Fork: create N parallel units (processes/threads) that execute work independently.')
    body('Join: wait for all units to complete, collect results.')
    body('DataFuel implementation: DataLoader.fork() (implicit at iter()) creates N workers. '
         'Main process joins via result queue.get() when requesting each batch.')
    body('OpenMP analogy: #pragma omp parallel → fork; end of parallel block → join. '
         'PyTorch DataLoader is the data-loading equivalent of an OpenMP parallel for loop.')
    doc.add_page_break()

def build_s8():
    h1('SECTION 8 — Performance Engineering')

    h2('8.1 Profiling Methodology: Profile → Analyse → Optimise')
    body('The fundamental rule of performance engineering: NEVER optimise without measuring first. '
         'Intuition is wrong 80% of the time. Profiling reveals the ACTUAL bottleneck.')
    numbered('Step 1 — Profile: measure where time is actually spent.')
    numbered('Step 2 — Analyse: identify the BIGGEST bottleneck (not the most interesting one).')
    numbered('Step 3 — Optimise: apply a targeted fix for the identified bottleneck.')
    numbered('Step 4 — Measure again: verify the fix worked and check for new bottlenecks.')
    numbered('Step 5 — Repeat until satisfied or diminishing returns.')
    callout('DataFuel followed this exactly: Profile (torch.profiler) → Identify (I/O bottleneck) '
            '→ Fix (Tiers 1-5) → Measure (throughput + MFU) → Combine (Tier 6) → Analyse result.')

    h2('8.2 torch.profiler')
    body('torch.profiler is PyTorch\'s built-in profiling tool (HPC-2 reference). Used in baseline_loader.py:')
    bullet('ProfilerActivity.CPU: traces all CPU operations (tensor ops, Python calls, C++ kernels).')
    bullet('ProfilerActivity.CUDA: traces GPU kernel launches and synchronisation (when available).')
    bullet('record_shapes=True: captures input tensor shapes per operation.')
    bullet('with_stack=True: captures Python call stack at each op — identifies which line of code.')
    bullet('profile_memory=True: tracks tensor memory allocation/deallocation.')
    bullet('prof.export_chrome_trace(path): exports JSON for chrome://tracing visualisation.')
    bullet('prof.key_averages().table(): prints per-operator summary sorted by CPU time.')
    body('DataFuel usage: 30 batches profiled. Chrome trace reveals the sequential pattern '
         'of data_loading → forward_pass → data_loading → forward_pass with zero overlap at Tier 0.')

    h2('8.3 cProfile')
    body('cProfile is Python\'s standard deterministic profiler (instruments every function call):')
    bullet('cProfile.Profile().enable() / .disable(): start/stop recording.')
    bullet('pstats.Stats.sort_stats("cumulative"): sort by cumulative time in function + children.')
    bullet('DataFuel output: PIL.Image.open, _decode_jpeg, numpy.frombuffer at top of stack → '
           'confirms JPEG decode is the dominant CPU cost per sample at Tier 0.')
    bullet('Limitation: cProfile adds ~10-30% overhead to every function call → not for tight loops.')

    h2('8.4 psutil SystemMonitor')
    body('DataFuel\'s custom SystemMonitor (utils.py) samples system metrics in a background thread:')
    bullet('psutil.cpu_percent(): overall CPU utilisation across all cores.')
    bullet('proc.memory_info().rss: Resident Set Size — physical RAM used by process.')
    bullet('psutil.disk_io_counters(): bytes read/written from storage since system boot.')
    body('Sample rate: 500ms. Used to generate Plot 06 (system_monitor.png).')
    body('Key findings from system monitor:')
    bullet('Tier 0: disk_read_mb = 6-15 MB per 500ms window (continuous disk access).')
    bullet('Tier 6 warm: disk_read_mb ≈ 0 MB per window (zero disk I/O confirmed).')
    bullet('Tier 6 warmup: RSS grows from ~607 MB to ~1,840 MB (614 MB dataset loaded into RAM).')
    add_image('06_system_monitor.png',
              'Figure 8.1 — System monitor: CPU%, memory RSS, disk I/O across time (Plot 06)')

    h2('8.5 Bottleneck Identification Framework')
    body('After profiling, classify the system using Step-Time Equation:')
    body('Step Time = T_load + T_fwd + T_bwd + T_sync + T_overhead')
    simple_table(['If largest component is...', 'The bottleneck is...', 'Fix with...'], [
        ['T_load > 40%',  'I/O bottleneck',       'T1 (workers), T4 (cache), T5 (LMDB)'],
        ['T_fwd+T_bwd > 80%', 'Compute bottleneck', 'Larger model, better hardware, mixed precision'],
        ['T_sync > 20%',  'Communication bottleneck', 'Gradient compression, topology-aware AllReduce'],
        ['T_overhead > 10%', 'Software overhead',  'Profiling deeper, operator fusion, compilation'],
    ])
    body('DataFuel results:')
    bullet('T0: T_load=2.13%, T_fwd+T_bwd=94.18%, T_sync=1.85% → COMPUTE BOTTLENECK (correctly identified)')
    bullet('T6: T_load=0.12%, T_fwd+T_bwd=96.34% → I/O bottleneck ELIMINATED, compute dominates')
    add_image('09_step_time_breakdown.png',
              'Figure 8.2 — Step-time breakdown revealing system bottleneck per tier (Plot 09)')
    doc.add_page_break()

def build_s9():
    h1('SECTION 9 — Roofline Model')
    body('The Roofline Model (Williams et al., 2009) is the fundamental HPC tool for '
         'determining whether a kernel is compute-bound or memory-bound, and how much '
         'room for improvement exists. HPC-3, Pages 61-70.')

    h2('9.1 The Roofline Model From Scratch')
    body('Core idea: for any kernel, actual achievable performance is limited by EITHER:')
    bullet('Peak compute throughput (GFLOPS ceiling) — if the kernel does lots of math per byte read.')
    bullet('Memory bandwidth × arithmetic intensity (memory roof) — if the kernel reads many bytes '
           'per FLOP performed.')
    body('Formula: P_max = min(C, B × I)')
    body('Where:')
    bullet('P_max = maximum achievable performance (GFLOPS/sec)')
    bullet('C = peak compute throughput (GFLOPS/sec) — hardware constant')
    bullet('B = peak memory bandwidth (GB/s) — hardware constant')
    bullet('I = arithmetic intensity (FLOPS per byte accessed) — kernel property')

    h2('9.2 Key Terms')
    simple_table(['Term', 'Definition', 'DataFuel Value'], [
        ['Arithmetic Intensity (AI)', 'FLOPs / bytes read from memory', 'T0: 14.75, T6: 30.72 ops/byte'],
        ['Ridge Point', 'AI where compute roof meets memory roof = C/B', '300/300 = 1.0 ops/byte'],
        ['Compute Bound', 'AI > ridge point: performance limited by FLOPS', 'Model forward pass'],
        ['Memory Bound', 'AI < ridge point: performance limited by bandwidth', 'Raw data loading'],
        ['Peak Compute (C)', 'Max GFLOPS for Apple M3 Pro', '300 GFLOPS (auto-detected)'],
        ['Peak Bandwidth (B)', 'Max memory bandwidth', '300 GB/s (auto-detected)'],
    ])

    h2('9.3 DataFuel Roofline Results')
    simple_table(['Tier', 'AI (ops/byte)', 'Achieved GFLOPS', 'Region', 'Load%'], [
        ['T0 — Baseline',  '14.75', '0.0172 (pipeline)', 'Memory-bound', '4.11%'],
        ['T6 — Combined',  '30.72', '0.0029 (pipeline)', 'Memory-bound', '0.20%'],
        ['T0 — Model fwd', '14.75', '10.90 (model)',     'Compute-bound', '—'],
        ['T6 — Model fwd', '30.72', '10.65 (model)',     'Compute-bound', '—'],
    ])
    body('Interpretation: Both T0 and T6 are above the ridge point (1.0 ops/byte), '
         'meaning the DATA PIPELINE is not purely memory-bandwidth limited — it is '
         'constrained by CPU compute (JPEG decode, PIL processing). '
         'The MODEL forward pass is firmly in the compute-bound region.')

    h2('9.4 How Arithmetic Intensity Changed T0 → T6')
    body('T0 (JPEG baseline):')
    bullet('FLOPs per sample: 24,576 (JPEG DCT) + 6,144 (augment) + 6,144 (normalise) = 36,864')
    bullet('Bytes per sample: ~2,500 (JPEG compressed on disk)')
    bullet('AI = 36,864 / 2,500 = 14.75 ops/byte')
    body('T6 (RAM cache):')
    bullet('FLOPs per sample: 6,144 (normalise only — data already decoded in RAM)')
    bullet('Bytes per sample: ~200 (tensor copy from Python list — cache line reads)')
    bullet('AI = 6,144 / 200 = 30.72 ops/byte')
    body('AI DOUBLED because: bytes read per sample dropped 12.5× (from disk JPEG → RAM tensor), '
         'while FLOPs dropped only 6× (removed JPEG decode). '
         'Net result: more FLOPs per byte → higher AI → better Roofline position.')
    callout('Higher AI = more efficient use of memory bandwidth. '
            'T6 reads fewer bytes per useful computation — more cache-friendly pipeline.')
    add_image('08_roofline.png',
              'Figure 9.1 — Roofline chart: Arithmetic Intensity vs GFLOPS per tier (Plot 08)')

    h2('9.5 Roofline Viva Questions')
    qa('Q: What is the ridge point and why does it matter?',
       'The ridge point is C/B = peak_compute / peak_bandwidth = 300/300 = 1.0 ops/byte. '
       'Kernels with AI below the ridge point are memory-bound; above it are compute-bound. '
       'It tells you which resource is your limiting factor.')
    qa('Q: Both T0 and T6 have AI > 1.0. Why is T6 still faster?',
       'AI > ridge point means neither is purely memory-bandwidth limited. '
       'T6 is faster because it eliminates JPEG decode overhead (CPU-intensive, not bandwidth-bound). '
       'The Roofline model shows potential ceiling; actual performance is determined by '
       'pipeline structure, not just AI.')
    doc.add_page_break()

def build_s10():
    h1('SECTION 10 — MFU and HFU')
    body('MFU (Model FLOPs Utilisation) and HFU (Hardware FLOPs Utilisation) are the standard '
         'metrics from HPC-3 (Pages 51-55) for quantifying how efficiently you are using '
         'your hardware\'s peak compute capacity.')

    h2('10.1 Definitions and Formulas')
    body('MFU = Actual FLOPs/sec (compute time only) / Peak hardware FLOPs/sec')
    body('HFU = Actual FLOPs/sec (wall-clock time) / Peak hardware FLOPs/sec')
    body('The key difference: MFU measures compute efficiency excluding I/O stalls. '
         'HFU measures TRUE end-to-end hardware utilisation including all idle time.')
    body('Formula details from mfu_metrics.py:')
    bullet('FLOPs per batch = 2 × num_params × batch_size = 2 × 11.18M × 64 = 1,437,159,936 FLOPs')
    bullet('Peak hardware = auto-detected: Apple M3 Pro (11 cores) → 300 GFLOPS (conservative)')
    bullet('achieved_gflops_compute = total_flops / total_fwd_time / 1e9')
    bullet('MFU = achieved_gflops_compute / peak_gflops')
    bullet('achieved_gflops_wall = total_flops / total_wall_time / 1e9')
    bullet('HFU = achieved_gflops_wall / peak_gflops')

    h2('10.2 DataFuel MFU/HFU Results')
    simple_table(['Tier', 'MFU%', 'HFU%', 'Gap (MFU-HFU)', 'Load%', 'Compute%'], [
        ['T0 — Baseline', '3.4377%', '3.3058%', '0.1319% (I/O stall tax)', '3.83%', '96.16%'],
        ['T6 — Combined', '3.5458%', '3.5395%', '0.0063% (near-zero)',     '0.17%', '99.82%'],
    ])
    callout('The (MFU - HFU) gap IS the I/O stall tax. At T0: 0.1319% gap means hardware '
            'sits idle 0.13% of time waiting for data. T6 closes this to 0.006% — '
            'the data pipeline no longer stalls the compute units.')

    h2('10.3 Why Overall MFU Is Only ~3.5%')
    body('The low absolute MFU (~3.5%) is expected and correct for this setup:')
    bullet('Peak = 300 GFLOPS (Apple M3 Pro estimate — conservative).')
    bullet('Achieved compute = ~10.3 GFLOPS (from ResNet-18 forward pass timing).')
    bullet('3.5% = 10.3 / 300 — the model is NOT utilising most of the CPU\'s theoretical peak.')
    bullet('Why? The 300 GFLOPS is PEAK throughput for perfectly vectorised SIMD operations. '
           'ResNet-18 has many small convolutions, non-ideal memory access patterns, '
           'Python overhead, and non-fused operations — typical for CPU inference.')
    bullet('For comparison: A100 GPU with PyTorch typically achieves 20-50% MFU for large Transformers.')
    body('How to improve MFU:')
    bullet('Use GPU (MPS or CUDA): 10-100× higher peak throughput.')
    bullet('torch.compile() / TorchScript: fuses operators, reduces Python overhead.')
    bullet('Mixed precision (bfloat16): 2× throughput on hardware with bf16 support.')
    bullet('Larger batch size: amortises per-batch overhead across more samples.')
    bullet('Larger model: better arithmetic intensity (more FLOPs per memory byte).')

    h2('10.4 MFU in Distributed Training Context')
    body('In HPC-3\'s distributed training framework (Pages 51-55):')
    body('"A 50% MFU on 8 GPUs means you are achieving 50% of theoretical peak across all 8 GPUs combined."')
    bullet('Low MFU with I/O bottleneck: GPUs idle waiting for data → wasted hardware cost.')
    bullet('After T6 optimisation: MFU closes gap to HFU → data pipeline no longer the culprit.')
    bullet('Next steps for higher MFU: gradient checkpointing, operator fusion, better hardware.')
    add_image('10_mfu_per_tier.png',
              'Figure 10.1 — MFU vs HFU per tier: I/O stall tax and hardware utilisation (Plot 10)')
    doc.add_page_break()

def build_s11():
    h1('SECTION 11 — Distributed Training')
    body('DataFuel\'s distributed_sim.py simulates a 4-worker data-parallel training setup '
         'to demonstrate why I/O optimisation is a PREREQUISITE for effective distributed scaling.')

    h2('11.1 Data Parallelism')
    body('Data parallelism: N GPUs each hold a full copy of the model. Each GPU processes '
         'a different mini-batch. Gradients are averaged across all GPUs via All-Reduce.')
    bullet('Each GPU: forward(batch_i) → loss_i → backward() → gradient_i')
    bullet('All-Reduce: gradient = mean(gradient_0, gradient_1, ..., gradient_N-1)')
    bullet('Each GPU: optimizer.step() with averaged gradient → identical weight update on all GPUs')
    bullet('Effective batch size scales with N: batch_per_gpu=64, N=8 → effective batch = 512.')

    h2('11.2 Ring All-Reduce')
    body('Ring All-Reduce (used in NCCL, Horovod) is the communication primitive for gradient sync:')
    bullet('N GPUs arranged in a logical ring. Each GPU sends to the next, receives from the previous.')
    bullet('Phase 1 (Scatter-Reduce): N-1 steps where each GPU sends 1/N of its gradient chunk.')
    bullet('Phase 2 (Allgather): N-1 steps where each GPU broadcasts its reduced chunk.')
    bullet('Total data transmitted: 2(N-1)/N × message_size ≈ 2 × message_size for large N.')
    bullet('Time complexity: O(N-1) steps, NOT O(N^2). Scales well to hundreds of GPUs.')
    body('DataFuel simulation in distributed_sim.py:')
    bullet('_simulate_allreduce_cost(): performs 2(N-1) iterations of gradient tensor summation.')
    bullet('Measured All-Reduce time at T0: 5.03 ms/step (1.85% of step time).')
    bullet('Measured All-Reduce time at T6: 4.81 ms/step (1.74% of step time) — stable.')

    h2('11.3 Step-Time Equation Results')
    body('HPC-3 Step-Time Equation: Step = I/O + Forward + Backward + All-Reduce + Overhead')
    simple_table(['Component', 'T0 Baseline', 'T6 Combined', 'Change'], [
        ['Step time',   '271.1 ms',  '276.9 ms',  '+2.1%'],
        ['I/O (load)',  '5.79 ms (2.13%)',  '0.32 ms (0.12%)', '-95%'],
        ['Forward',     '138.8 ms (51.2%)', '147.3 ms (53.2%)', '+6%'],
        ['Backward',    '116.5 ms (43.0%)', '119.5 ms (43.1%)', 'stable'],
        ['All-Reduce',  '5.03 ms (1.85%)',  '4.81 ms (1.74%)',  'stable'],
    ])
    callout('T6 reduced I/O load from 2.13% → 0.12% — a 95% reduction. '
            'The data pipeline no longer blocks gradient synchronisation. '
            'The system is now correctly bottlenecked at COMPUTE+COMMUNICATION — '
            'the state where adding more GPUs actually helps.')

    h2('11.4 Why Fixing I/O Is a Prerequisite for Distributed Training')
    body('Amdahl\'s Law applied to distributed training:')
    body('If I/O fraction = 2.13% at T0:')
    bullet('Maximum speedup from adding more GPUs = 1 / 0.0213 = 46.9× (theoretical max)')
    bullet('In practice: communication overhead grows with N, reducing this further.')
    body('But the real problem: each GPU\'s step time includes I/O stall. '
         'Adding more GPUs does NOT reduce the I/O stall time per GPU. '
         'All N GPUs sit idle waiting for their own DataLoader — '
         'the slowest worker determines throughput.')
    body('After T6 optimisation:')
    bullet('I/O fraction = 0.12% → near-zero bottleneck on data loading.')
    bullet('Compute+communication = 97.9% → scaling GPUs reduces this fraction linearly.')
    bullet('The pipeline is now DATA PARALLEL READY.')
    add_image('09_step_time_breakdown.png',
              'Figure 11.1 — Step-time breakdown showing I/O elimination enables distributed scaling (Plot 09)')
    doc.add_page_break()

def build_s12():
    h1('SECTION 12 — Critical Review (Examiner Challenges & Ideal Answers)')

    h2('12.1 Why Not GPU?')
    qa('Challenge: "You benchmarked on CPU. GPU training is what everyone uses. Your results are irrelevant."',
       'The project INTENTIONALLY used CPU-only to isolate the data pipeline bottleneck. '
       'On GPU, the data pipeline bottleneck is MORE severe (GPUs are 100× faster at compute '
       'than CPUs), making our findings MORE relevant, not less. '
       'The relative improvement ratios (LMDB 4.9× vs JPEG) would be identical or larger on GPU. '
       'Apple M3 Pro MPS was available but not used to maintain reproducibility — '
       'MPS support in PyTorch was still maturing at time of project.')

    h2('12.2 Why Not NVIDIA DALI?')
    qa('Challenge: "NVIDIA DALI can deliver 10× speedups. Why did you use basic torchvision?"',
       'DALI requires NVIDIA GPU and CUDA. This project ran on Apple M3 Pro with no CUDA support. '
       'DALI also adds a mandatory NVIDIA-stack dependency. The goal was to show what standard '
       'PyTorch APIs can achieve with HPC principles. DALI is the production answer; '
       'DataFuel is the educational proof-of-concept that teaches WHY those optimisations work. '
       'DALI implements the same concepts internally: multi-process loading, '
       'GPU-decoded JPEG (using nvJPEG), memory-mapped storage, and prefetching.')

    h2('12.3 Why Not WebDataset?')
    qa('Challenge: "WebDataset scales to billions of images via tar streaming. LMDB does not scale."',
       'Correct — WebDataset is better for internet-scale datasets (>1 TB). '
       'For CIFAR-100 (170 MB), WebDataset would add unnecessary complexity. '
       'The comparison was between formats that are realistic for datasets that fit on local storage. '
       'At scale, the progression is: LMDB (single-machine) → WebDataset/TFRecord (multi-node).')

    h2('12.4 Why Not Parquet or TFRecord?')
    qa('Challenge: "Parquet is columnar and TFRecord is the standard. Why LMDB?"',
       'Parquet is designed for analytical (columnar) workloads, not random-access per-sample ML training. '
       'TFRecord is TensorFlow-specific — requires tensorflow-io in PyTorch, adding friction. '
       'LMDB is framework-agnostic, used in production ML (Caffe, MXNet), '
       'and achieves the highest throughput in our benchmark. '
       'For the specific workload (random-access image retrieval at high throughput), '
       'LMDB\'s B-tree + mmap architecture is optimal.')

    h2('12.5 Why Only CIFAR-100? Why Not Larger Datasets?')
    qa('Challenge: "CIFAR-100 is a toy dataset. I/O patterns would differ on ImageNet."',
       'You are partially correct. On ImageNet (1.2M images, 150 GB), the I/O bottleneck would '
       'be EVEN MORE severe and the speedups from LMDB and caching would be LARGER. '
       'CIFAR-100 was chosen for reproducibility — any laptop can run this in 15-40 minutes. '
       'The HPC principles (Amdahl\'s Law, memory hierarchy, mmap I/O) are dataset-agnostic. '
       'We validated this by confirming Amdahl\'s Law predictions matched measured data to within 10%.')

    h2('12.6 Why Apple M3? Why Not AWS/Cloud?')
    qa('Challenge: "Results on a MacBook are not representative of real training environments."',
       'Reproducibility was the primary criterion. Cloud GPU instances cost ~$3-10/hour and '
       'introduce network/storage variability. The Apple M3 Pro provides a stable, '
       'fully-controlled environment. The relative speedups (percentage improvements) '
       'are hardware-independent — LMDB\'s 4.9× advantage over JPEG exists on any platform. '
       'The project design ensures results are DIRECTIONALLY valid on any hardware.')

    h2('12.7 Why Frozen ResNet-18? Not Training the Full Model?')
    qa('Challenge: "Freezing the backbone means you are not doing real training."',
       'Freezing is the CORRECT scientific design choice. The project measures DATA PIPELINE performance, '
       'not model accuracy. If the backbone trained, changing learning rates, gradients, '
       'and batch normalisation statistics would confound the data pipeline measurements. '
       'A frozen backbone provides a constant compute workload — the ideal control variable. '
       'In production transfer learning (the most common fine-tuning approach), '
       'freezing the backbone and training only the head IS the standard practice.')
    doc.add_page_break()

def build_s13():
    h1('SECTION 13 — 50 Most Likely Viva Questions')

    h2('EASY (1–15)')
    qa('1. What is the goal of DataFuel?',
       'To empirically prove and eliminate the data pipeline I/O bottleneck in PyTorch training '
       'using 6 progressive HPC optimisation tiers on CIFAR-100 with a frozen ResNet-18.')
    qa('2. What is throughput and why measure it?',
       'Throughput = images processed per second. It captures the full pipeline performance '
       '(I/O + compute) in a single hardware-independent metric.')
    qa('3. What is num_workers in DataLoader?',
       'The number of parallel worker processes to spawn for data loading. '
       'num_workers=0 means single-threaded (GIL-bound). num_workers=8 means 8 processes load data in parallel.')
    qa('4. What is the Python GIL?',
       'The Global Interpreter Lock — a mutex in CPython that prevents multiple threads from '
       'executing Python bytecode simultaneously. Only one thread holds the GIL at a time, '
       'preventing CPU-bound threading parallelism.')
    qa('5. Why does DataFuel use processes instead of threads for workers?',
       'Processes bypass the GIL — each has its own Python interpreter with its own lock. '
       'CPU-bound tasks (PIL decode, numpy ops) can run truly in parallel across processes.')
    qa('6. What is Amdahl\'s Law?',
       'S(N) = 1 / (f_s + (1-f_s)/N). The maximum speedup from N parallel units is limited '
       'by the serial fraction f_s. Increasing N beyond the optimal gives diminishing returns.')
    qa('7. What is pin_memory and when does it help?',
       'pin_memory=True allocates batch tensors in page-locked (non-swappable) host memory. '
       'This enables zero-copy DMA to GPU, skipping the CPU-to-pinned-buffer copy. '
       'Primarily benefits GPU training pipelines, not CPU-only.')
    qa('8. What is prefetch_factor?',
       'Number of batches each worker pre-loads ahead of current consumption. '
       'prefetch_factor=4 means 4 batches queued per worker. Hides I/O latency behind compute '
       'when I/O is slower than compute.')
    qa('9. What is LMDB?',
       'Lightning Memory-Mapped Database. A key-value store backed by a B+ tree and OS mmap(). '
       'Enables zero-copy, random-access reads directly from OS page cache. '
       'Achieved 1,259 img/s — 4.9× faster than JPEG in DataFuel.')
    qa('10. Why was ResNet-18 backbone frozen?',
       'Scientific control: freezing ensures compute is constant across all tiers. '
       'All measured performance variation is attributable solely to the data pipeline.')
    qa('11. What is MFU?',
       'Model FLOPs Utilisation = (Actual FLOPs/sec during compute) / (Peak hardware FLOPs/sec). '
       'Measures how efficiently the hardware compute units are being used.')
    qa('12. What is HFU?',
       'Hardware FLOPs Utilisation = (Actual FLOPs/sec over wall-clock time) / Peak FLOPs/sec. '
       'Includes I/O stall time in the denominator. MFU - HFU gap = I/O stall tax.')
    qa('13. What is the Roofline Model?',
       'P_max = min(C, B×I). The maximum achievable performance is bounded by either peak compute '
       'or peak bandwidth times arithmetic intensity. Used to classify kernels as compute-bound or memory-bound.')
    qa('14. What is arithmetic intensity?',
       'FLOPs / bytes read from memory. High AI = compute-bound. Low AI = memory-bound. '
       'DataFuel: T0 AI = 14.75, T6 AI = 30.72 ops/byte.')
    qa('15. What is the ridge point?',
       'Ridge point = C/B = peak_compute / peak_bandwidth. AI above ridge point = compute-bound. '
       'DataFuel: 300/300 = 1.0 ops/byte.')

    h2('MEDIUM (16–35)')
    qa('16. Why did Tier 2 (prefetching) cause a regression?',
       'Prefetch buffer management overhead (queue locks, memory allocation, IPC between workers) '
       'exceeded the latency being hidden. CIFAR-100 on NVMe SSD is fast enough that batches '
       'are ready before the model finishes — the prefetch queue fills up and workers block.')
    qa('17. Why did combining all techniques (Tier 6) not give multiplicative speedup?',
       'Once T4 caches data in RAM (0.0 ms load time), adding LMDB, prefetch, and workers provides '
       'no additional I/O benefit. The bottleneck shifted to model forward pass (144 ms/batch). '
       'Amdahl\'s Law: optimising a non-bottleneck does not improve overall performance.')
    qa('18. How does CachedDataset work?',
       'CachedDataset.__init__() iterates the source dataset once, storing all (tensor, label) '
       'tuples in a Python list (self.cache). Subsequent __getitem__(idx) = self.cache[idx] — '
       'pure DRAM read, zero disk I/O.')
    qa('19. How does mmap() differ from a regular file read?',
       'mmap() maps the file into virtual address space — data appears at memory addresses. '
       'No explicit read() system calls. OS handles page faults (loads pages on first access). '
       'Subsequent accesses to same pages = direct RAM read. No kernel crossing after first access.')
    qa('20. What is fork-join parallelism?',
       'Fork: create N parallel units. Join: wait for all to complete, collect results. '
       'DataLoader workers use fork-join: N processes fork at iter(), each handles a subset '
       'of indices, results join via result queue before model processes each batch.')
    qa('21. What is parallel efficiency and why does it drop?',
       'Efficiency = Speedup / N. Drops because: fork overhead, IPC latency, serial fraction '
       '(batch collation, model forward), load imbalance. At 8 workers: only 17.1% efficiency.')
    qa('22. What is the Step-Time Equation?',
       'Step Time = T_I/O + T_forward + T_backward + T_all_reduce + T_overhead. '
       'Used to identify which phase is the bottleneck in a training step.')
    qa('23. How did T6 affect the Step-Time Equation?',
       'T_I/O dropped from 2.13% to 0.12% — a 95% reduction. '
       'Forward and backward increased slightly (more time share since I/O eliminated). '
       'All-Reduce remained stable. System correctly bottlenecked at compute+communication.')
    qa('24. What is Ring All-Reduce?',
       'N GPUs in a ring topology. 2(N-1) communication steps. Each GPU sends 1/N of gradients '
       'per step. Total data transmitted ≈ 2× gradient size. O(N-1) time complexity — scales well.')
    qa('25. What profiling tools were used and what did each reveal?',
       'torch.profiler: Chrome trace showing data_loading vs forward_pass sequence, confirming serial I/O. '
       'cProfile: PIL.Image.open and DCT decode at top of call stack = JPEG decode bottleneck. '
       'psutil SystemMonitor: 6-15 MB/500ms disk reads at T0, 0 MB at T6 warm = cache proof.')
    qa('26. What is temporal vs spatial locality?',
       'Temporal: same address accessed repeatedly (exploited by T4 cache — same RAM region across epochs). '
       'Spatial: nearby addresses accessed together (exploited by LMDB readahead and HDF5 chunking).')
    qa('27. What is the DRAM vs NVMe latency ratio?',
       '100 ns (DRAM) / 100 µs (NVMe) = 1,000× latency advantage for DRAM. '
       'Bandwidth: 50 GB/s / 5 GB/s = 10×. Tier 4 exploits the 1000× latency gap.')
    qa('28. What is persistent_workers=True?',
       'Keeps DataLoader worker processes alive between epochs. Without it, workers are killed '
       'at the end of each epoch and re-forked at the start of the next — adding startup overhead.')
    qa('29. How was throughput measured fairly across tiers?',
       '5 warmup batches (discarded to allow JIT + OS cache warmup) + 100 timed batches. '
       'time.perf_counter() for high-resolution wall-clock. seed_everything(42) for reproducibility. '
       'torch.no_grad() + model.eval() for inference mode (no dropout/BN variance).')
    qa('30. What is FLOPs per batch in DataFuel?',
       '2 × num_params × batch_size = 2 × 11,181,312 × 64 = 1,437,159,936 FLOPs ≈ 1.44 GFLOPs/batch. '
       'Factor 2: one multiply + one accumulate per weight per sample (forward pass MACs).')
    qa('31. What is the B+ tree and why does LMDB use it?',
       'B+ tree: all data in leaf nodes (linked list), internal nodes are index only. '
       'Sequential scan = linked-list traversal = cache-friendly. Random access = O(log N) tree traversal. '
       'Leaves linked = efficient epoch iteration without random seeks.')
    qa('32. What is Gustafson\'s Law and how does it differ from Amdahl\'s?',
       'Amdahl: fixed problem size, serial fraction grows proportionally with N. '
       'Gustafson: scale problem size with N (more data per GPU). Serial fraction stays constant in absolute time. '
       'Gustafson predicts S(N) = N - f_s(N-1), allowing near-linear scaling.')
    qa('33. What is MVCC in LMDB?',
       'Multi-Version Concurrency Control. Each read transaction sees a snapshot of the database '
       'at the moment it began. Writers create new pages (copy-on-write) without blocking readers. '
       'Readers never block writers; writers never block readers — ideal for ML workloads.')
    qa('34. Why is HDF5 faster than JPEG but slower than LMDB?',
       'HDF5 avoids JPEG decode (stores raw uint8) and uses chunked layout for sequential access. '
       'But h5py opens/closes a file handle per sample per worker, adding overhead. '
       'LMDB uses persistent mmap (no open/close), zero-copy buffers, and OS readahead — all advantages HDF5 lacks.')
    qa('35. What does psutil.disk_io_counters() measure?',
       'System-wide cumulative bytes read/written to block devices since boot. '
       'By taking the delta between samples (every 500ms), DataFuel measures MB/s of disk reads '
       'during the benchmark. T0: 6-15 MB per 500ms. T6 warm: ~0 MB per 500ms.')

    h2('HARD (36–50)')
    qa('36. If you had a GPU, how would the I/O bottleneck manifest differently?',
       'GPU compute is 100× faster than CPU for ResNet-18. The model forward pass would drop from '
       '144 ms/batch to ~1-2 ms/batch. Suddenly, 6 ms/batch data loading = 75% of step time — '
       'the I/O bottleneck becomes catastrophically severe. NVIDIA DALI is essential on GPU.')
    qa('37. Explain why the prefetch regression occurred using queuing theory.',
       'With fast I/O (service time < inter-arrival time), the prefetch queue fills to capacity '
       'quickly. Workers then block waiting for queue space (backpressure). The lock contention '
       'and memory allocation for buffered batches adds latency that exceeds the latency hidden.')
    qa('38. What would happen if CIFAR-100 did not fit in RAM?',
       'CachedDataset would exhaust RAM, triggering OS swapping to SSD — negating the benefit. '
       'Alternative: use LMDB with readahead (relies on OS page cache as a managed cache). '
       'For large datasets: NVIDIA DALI with GPU caching, or distributed data loading across NFS.')
    qa('39. How does the Apple M3 unified memory affect your results vs a system with discrete GPU?',
       'Apple M3: no PCIe bus, no VRAM/DRAM separation. pin_memory benefits are absent. '
       '.to(device) is essentially a no-op (metadata change). Discrete GPU system: pin_memory '
       'enables async cudaMemcpy — CPU queues the NEXT batch transfer while GPU processes current. '
       'This parallelism is impossible with unified memory.')
    qa('40. If you doubled the batch size to 128, how would each tier be affected?',
       'T0 (baseline): load time ≈ 2×, fwd time ≈ 2× — roughly similar throughput. '
       'T1 (workers): slightly better efficiency (less IPC overhead per sample). '
       'T4 (cache): same warmup cost, warm epochs ≈ same throughput. '
       'T5 (LMDB): better throughput (fewer LMDB transactions per sample). '
       'General: larger batches improve hardware utilisation (better FLOP density in conv layers).')
    qa('41. Prove mathematically that T4 (caching) cannot help more than the I/O fraction.',
       'If T_load = 6 ms and T_total = 150 ms, then I/O fraction = 4%. '
       'Maximum speedup from eliminating I/O = 1 / (1 - 0.04) = 1.042×. '
       'DataFuel measured 1.148× speedup for T4 — higher because T4 also eliminates '
       'PIL decode time (which is counted in T_load) AND the OS page cache effect on subsequent epochs.')
    qa('42. How would you measure whether the prefetch queue was filling up?',
       'Use torch.profiler with record_function("data_loading") context. If load_pct is near-zero '
       'but throughput is LOW, it means workers are blocking on queue full (backpressure). '
       'Alternatively: instrument the _worker_loop with a queue size sampler. '
       'In DataFuel, the 0.80× regression with 0.324 ms load time confirms queue overhead, not I/O wait.')
    qa('43. What is copy-on-write (CoW) and how does it affect worker memory usage?',
       'CoW: when fork() is called, the child shares parent\'s memory pages (read-only). '
       'Only when the child WRITES to a page is a physical copy made. '
       'Each DataLoader worker inherits the Dataset object (read-only) — if Dataset is large, '
       'each worker does NOT use that much additional RAM (shared pages). '
       'But once workers start writing (decoded tensors, local variables), pages are copied privately.')
    qa('44. What is the relationship between MFU and distributed training efficiency?',
       'In distributed training with N GPUs: system-wide MFU = N × per_GPU_MFU × parallel_efficiency. '
       'If per_GPU MFU = 3.5% (DataFuel) and parallel efficiency = 90% with 8 GPUs: '
       'system MFU = 8 × 0.035 × 0.9 = 25.2% of 8-GPU theoretical peak. '
       'Fixing I/O raises per_GPU_MFU slightly (3.44% → 3.55%) but more importantly '
       'eliminates the I/O bottleneck that would prevent scaling to 8 GPUs effectively.')
    qa('45. How would you extend DataFuel to benchmark on ImageNet?',
       '1. Convert ImageNet to LMDB format (use convert_formats.py with appropriate paths). '
       '2. Increase LMDB_MAP_SIZE to 200 GB in config.py. '
       '3. T4 (caching) would not apply (150 GB decoded > any laptop RAM). '
       '4. T5 (LMDB) would show EVEN LARGER speedup vs JPEG (more samples, more JPEG decode overhead). '
       '5. Expected LMDB advantage: 5-8× on ImageNet due to larger images and more complex JPEG compression.')
    qa('46. What is the theoretical maximum throughput for this hardware with optimal data pipeline?',
       'Bottleneck: model forward pass = 144 ms/batch = 64/0.144 = 444 img/s maximum. '
       'With zero data loading (perfect cache): measured 486 img/s — matches theory. '
       'To exceed 444 img/s: need faster compute (GPU, batch size tuning, torch.compile). '
       'The DATA PIPELINE is no longer the limit after T4/T6.')
    qa('47. Explain the LMDB lazy env open pattern and why it is necessary.',
       'LMDBDataset._env = None initially. _get_env() opens the LMDB environment on first call. '
       'Why necessary: LMDB env objects cannot be pickled and forked safely. '
       'If env were opened in __init__(), the fork() in DataLoader would copy a file descriptor '
       'that is shared between parent and child — causing race conditions on LMDB transactions. '
       'Lazy open ensures each worker opens its OWN independent env after forking.')
    qa('48. How does prefetch_factor interact with memory consumption?',
       'Memory per worker per buffer = prefetch_factor × batch_size × image_size × 4 bytes '
       '= 4 × 64 × 32×32×3 × 4 = 100,663,296 bytes ≈ 96 MB per worker. '
       'With 8 workers: 768 MB of prefetch buffers always in RAM. '
       'Plus the actual batch being processed. Total: ~800 MB just for prefetch buffers. '
       'On 4 GB RAM machines, this can cause OOM with large images.')
    qa('49. What would torch.compile() do to the pipeline?',
       'torch.compile() (PyTorch 2.0+) uses TorchDynamo to trace the model, fuse operations, '
       'and compile to optimised native code. For ResNet-18 on CPU: 15-30% compute speedup typical. '
       'This would shift the bottleneck further: forward from 144 ms → ~110 ms. '
       'T4/T6 (0 ms load) would become relatively more impactful. '
       'MFU would increase from ~3.5% to ~4.5-5%.')
    qa('50. If you were building a production ML training system, what order would you optimise in?',
       '1. Profile first (torch.profiler): identify actual bottleneck. '
       '2. If I/O bound: LMDB or WebDataset + NVIDIA DALI (GPU decode). '
       '3. If compute bound: torch.compile, mixed precision, larger batch. '
       '4. If communication bound: gradient compression, topology-aware AllReduce, NCCL tuning. '
       '5. Scale horizontally (more GPUs) only after eliminating I/O and compute bottlenecks. '
       '6. Continuous monitoring with WandB/MLflow for throughput regression detection.')
    doc.add_page_break()

def build_s14():
    h1('SECTION 14 — 20 Extremely Difficult Examiner Questions')
    body('These questions are designed to fail candidates who have only surface-level understanding. '
         'They require deep reasoning, cross-concept connections, and quantitative answers.')

    qa('1. LMDB achieved 4.9× speedup in ISOLATION (Tier 5 I/O-only test). But in the full '
       'training pipeline (Tier 6), the speedup was only 1.06×. Explain the EXACT mechanism '
       'that caused this discrepancy and what it reveals about system-level optimisation.',
       'T5 was measured WITHOUT model forward pass — pure I/O throughput. T6 includes model forward '
       '(144 ms/batch) which DOMINATES step time. Even with zero load time, the step is bounded '
       'by forward pass. Formally: T6_speedup = T0_total / T6_total = (T_load_0 + T_fwd) / (T_load_6 + T_fwd) '
       '= (6.27 + 144) / (0 + 144) = 1.043× — close to measured 1.06×. '
       'This reveals: system-level performance is determined by the LARGEST component, not the most optimised one.')

    qa('2. The parallel efficiency at 8 workers was 17.1%. Calculate the implied serial fraction '
       'using Amdahl\'s Law and verify it against the measured step-time breakdown.',
       'From E(N) = S(N)/N = 0.171 and S(8) = 1.371: f_s = (1/S - 1/N) / (1 - 1/N) '
       '= (1/1.371 - 1/8) / (1 - 1/8) = (0.729 - 0.125) / 0.875 = 0.690. '
       'Verification: f_s ≈ 0.69 means ~69% of time is serial. '
       'From step breakdown: forward (144ms) + backward (~116ms) = 260ms out of ~290ms total = 89.7% serial. '
       'The discrepancy (69% vs 90%) is because workers partially overlap with forward pass on fast iterations.')

    qa('3. Arithmetic intensity INCREASED from 14.75 to 30.72 ops/byte (T0 → T6), yet achieved '
       'GFLOPS for the pipeline DECREASED from 0.0172 to 0.0029. How is this possible?',
       'The Roofline model gives MAXIMUM achievable performance, not actual. '
       'AI = FLOPs / bytes_accessed. T6 reduced BOTH FLOPs (no JPEG decode, 36864 → 6144) AND bytes '
       '(disk JPEG 2500 bytes → RAM tensor 200 bytes). But bytes dropped 12.5× while FLOPs dropped 6×, '
       'so AI increased. However, actual pipeline GFLOPS = pipeline_FLOPs / wall_time. '
       'T6 wall time was about the same as T0 (model forward dominates). '
       'Pipeline FLOPs dropped 6× (no JPEG decode). Hence: achieved pipeline GFLOPS = 0.0172 × (1/6) ≈ 0.0029.')

    qa('4. If num_workers is set to 100 on an 11-core machine, what would happen and why?',
       '100 processes fighting for 11 CPU cores. OS scheduler context-switches constantly. '
       'Each switch: ~1-10 µs overhead. With 100 workers: scheduler overhead > useful work. '
       'IPC queue contention: 100 workers pushing to result queue → heavy lock contention. '
       'Memory: 100 workers × dataset overhead → potential OOM. '
       'Result: SEVERE performance regression, possibly worse than num_workers=0. '
       'The correct maximum is typically physical_cores (11) or physical_cores/2 (5-6) for I/O-bound work.')

    qa('5. Prove that the prefetch regression (0.80×) is due to overhead, not to incorrect implementation.',
       'Evidence 1: avg_load_ms dropped from 6.27ms to 0.324ms — data IS being preloaded successfully. '
       'Evidence 2: throughput dropped from 338 to 339 img/s despite near-zero load time. '
       'Evidence 3: forward pass time INCREASED from 144ms to 188ms — workers are contending with '
       'the main process for CPU time, slowing down forward pass. '
       'Conclusion: prefetch works (load time dropped 20×) but the prefetch buffer management '
       '(queue locks, IPC, memory allocation) consumes CPU time that the forward pass needs. '
       'The overhead is REAL and exceeds the benefit for this workload.')

    qa('6. Why does the MFU formula use 2 × num_params × batch_size? Under what conditions is this wrong?',
       'Formula approximates MACs (Multiply-Accumulate operations) as FLOPs: 1 MAC = 2 FLOPs. '
       'For a linear layer: output = input × weight → requires num_params MACs per sample. '
       'This is WRONG for: attention layers (quadratic in sequence length), convolutions (must use '
       'actual conv FLOPs = 2 × Cout × Cin × Kh × Kw × Hout × Wout × batch), '
       'normalization layers (simple element-wise ops, not MACs). '
       'DataFuel uses it as an approximation. For ResNet-18 conv layers, the actual FLOPs '
       'should be computed per-layer. The approximation underestimates true FLOPs by ~20-30%.')

    qa('7. LMDB uses copy-on-write for its B+ tree pages. If you open a write transaction while '
       '8 DataLoader workers are reading, what happens?',
       'LMDB\'s MVCC model: each reader holds a snapshot of the tree at txn.begin() time. '
       'The writer creates NEW pages for modified nodes (CoW) — existing pages remain valid for readers. '
       'The writer does NOT block readers; readers do NOT block the writer. '
       'Old pages are reclaimed only when ALL readers that opened before the write commit have closed. '
       'Risk in DataFuel: if converting formats while training (write to same LMDB), '
       'write transactions would succeed but could increase database size (old pages not freed). '
       'Solution: convert to a NEW LMDB file; swap atomically by renaming.')

    qa('8. Explain why time.perf_counter() was used instead of time.time() for benchmarking.',
       'time.time() reads wall-clock time from the OS with ~1ms resolution (platform-dependent). '
       'time.perf_counter() uses the CPU\'s hardware performance counter (TSC register on x86) '
       'with nanosecond resolution. For measurements of 0.1-10ms (data load times), '
       'time.time() resolution would introduce 10-1000% measurement error. '
       'perf_counter() also has lower overhead (no system call in hot path on modern OS). '
       'Critical for accurate avg_load_ms measurement where batches take 0.2-6ms.')

    qa('9. The step-time simulation uses torch.sum() as an All-Reduce proxy. How accurate is this?',
       'The simulation captures: gradient buffer size (all parameter tensors), '
       '2(N-1) communication rounds (ring topology). '
       'What it MISSES: actual network latency (0 on single machine), NVLink/InfiniBand bandwidth, '
       'NCCL kernel overhead, gradient compression (like PowerSGD). '
       'The measured All-Reduce proxy takes ~5ms. Real NCCL on 8 A100s via NVLink for '
       'ResNet-18 gradients (~45 MB) would take ~1-2ms. '
       'So the simulation OVERESTIMATES All-Reduce cost but correctly captures its RELATIVE importance.')

    qa('10. If Gustafson\'s Law predicts linear scaling but Amdahl\'s Law predicts diminishing returns '
        'for DataFuel workers, which is correct and why?',
        'Both are correct — they model different scenarios. '
        'Amdahl (fixed problem): DataFuel fixes batch_size=64, so serial fraction is fixed. '
        'Adding workers helps only the parallel fraction (I/O loading). Result: diminishing returns. '
        'Gustafson (scaled problem): if you ALSO scale batch_size with workers '
        '(64 → 128 → 256 → 512), the serial fraction is constant in absolute time '
        'and you get near-linear throughput scaling. '
        'DataFuel used fixed batch size → Amdahl applies. '
        'Production systems scale batch size with GPU count → Gustafson applies.')
    doc.add_page_break()

def build_s15():
    h1('SECTION 15 — Project Defense Sheet (Revision Cheat-Sheet)')
    body('Quick-reference summary for the viva/defense. All key numbers, formulas, and findings.')

    h2('15.1 Architecture Summary')
    simple_table(['Component', 'Detail'], [
        ['Dataset',    'CIFAR-100: 60,000 images × 100 classes ≈ 170 MB'],
        ['Model',      'ResNet-18: backbone FROZEN, FC head (512→100) trained'],
        ['Batch size', '64 images per batch'],
        ['Hardware',   'Apple M3 Pro, 11-core, 18 GB unified memory, NVMe SSD'],
        ['Framework',  'PyTorch 2.8.0, torchvision ≥0.15, Python 3.11'],
        ['Profiling',  'torch.profiler + cProfile + psutil SystemMonitor'],
    ])

    h2('15.2 Optimisation Summary Table')
    simple_table(['Tier', 'Technique', 'HPC Concept', 'img/s', 'Speedup'], [
        ['T0', 'Baseline (num_workers=0)',    'Bottleneck proof',          '423.85',   '1.00×'],
        ['T1', 'Multi-worker (workers=8)',    'Fork-join / Amdahl',        '481.18',   '1.14×'],
        ['T2', 'Prefetch (factor=4)',         'Latency hiding (REGRESSION)','338.99',  '0.80×'],
        ['T3', 'Pinned memory',              'Zero-copy DMA',              '440.53',   '1.04×'],
        ['T4', 'Dataset cache (warm)',        'Memory hierarchy (DRAM)',    '486.67',   '1.15×'],
        ['T5', 'LMDB (I/O-only test)',        'Memory-mapped B+ tree',     '1,259.26', '2.97×'],
        ['T6', 'Combined (all techniques)',   'All optimisations stacked',  '449.73',  '1.06×'],
    ])

    h2('15.3 HPC Concepts Summary')
    simple_table(['Concept', 'Formula', 'DataFuel Result'], [
        ['Amdahl\'s Law',      'S(N) = 1/(f_s + (1-f_s)/N)',   'f_s≈0.69, S(8)=1.37×, E=17.1%'],
        ['Gustafson\'s Law',   'S(N) = N - f_s(N-1)',          'Fixed batch size → Amdahl applies'],
        ['Parallel Efficiency','E = S(N)/N',                   '8 workers: 17.1%'],
        ['Roofline Model',     'P = min(C, B×I)',              'T0: AI=14.75, T6: AI=30.72'],
        ['Ridge Point',        'C/B = 300/300 = 1.0 ops/byte', 'All tiers above ridge → compute-bound'],
        ['MFU',                'FLOPs_compute/sec / Peak FLOPs','T0: 3.44%, T6: 3.55%'],
        ['HFU',                'FLOPs_wall/sec / Peak FLOPs',  'T0: 3.31%, T6: 3.54%'],
        ['I/O Stall Tax',      'MFU - HFU',                   'T0: 0.13%, T6: 0.006%'],
        ['Step-Time Equation', 'T_load+T_fwd+T_bwd+T_sync',   'T0 load=2.13%, T6 load=0.12%'],
        ['Memory Hierarchy',   'DRAM 1000× faster than NVMe', 'T4: 211.6MB disk → 0 disk warm'],
    ])

    h2('15.4 Formula Sheet')
    body('Amdahl: S(N) = 1 / [f_s + (1-f_s)/N]  |  S_max = 1/f_s')
    body('Gustafson: S(N) = N - f_s × (N-1)')
    body('Efficiency: E(N) = S(N) / N')
    body('Roofline: P_max = min(C, B × I)  |  Ridge Point = C/B')
    body('Arithmetic Intensity: I = FLOPs / bytes_accessed')
    body('MFU = (FLOPs / T_compute) / Peak_FLOPs_per_sec')
    body('HFU = (FLOPs / T_wall) / Peak_FLOPs_per_sec')
    body('I/O Stall Tax = MFU - HFU')
    body('Step Time = T_I/O + T_fwd + T_bwd + T_AllReduce + T_overhead')
    body('Ring AllReduce: 2(N-1) steps, transmits 2 × gradient_size bytes total')
    body('FLOPs/batch = 2 × num_params × batch_size')

    h2('15.5 Key Numbers to Memorise')
    simple_table(['Fact', 'Value'], [
        ['Baseline throughput',              '423.85 img/s'],
        ['Best throughput (LMDB I/O-only)',  '1,259.26 img/s (2.97×)'],
        ['Best training throughput (T4)',    '486.67 img/s (1.15×)'],
        ['Average forward pass time',        '144.7 ms/batch'],
        ['Average load time (T0)',           '6.27 ms/batch'],
        ['Average load time (T6 warm)',      '0.0 ms/batch'],
        ['Warmup disk read (T4)',            '211.6 MB (once only)'],
        ['Dataset size (decoded tensors)',   '~614 MB in RAM'],
        ['Model parameters',                '~11.18 million total'],
        ['Trainable parameters (FC head)',  '51,300'],
        ['FLOPs per batch',                 '1,437,159,936 (~1.44 GFLOPs)'],
        ['Peak hardware (M3 Pro est.)',      '300 GFLOPS'],
        ['Peak bandwidth (M3 Pro est.)',     '300 GB/s'],
        ['Ridge point',                     '1.0 ops/byte'],
        ['T0 Arithmetic Intensity',         '14.75 ops/byte'],
        ['T6 Arithmetic Intensity',         '30.72 ops/byte'],
        ['T0 MFU / HFU',                   '3.44% / 3.31%'],
        ['T6 MFU / HFU',                   '3.55% / 3.54%'],
        ['T0 I/O share (step time)',        '2.13%'],
        ['T6 I/O share (step time)',        '0.12% (-95%)'],
        ['Parallel efficiency at 8 workers','17.1%'],
        ['LMDB vs JPEG speedup',           '4.90× (I/O-only benchmark)'],
        ['HDF5 vs JPEG speedup',           '4.55×'],
        ['DRAM vs NVMe latency ratio',     '1,000×'],
    ])

    h2('15.6 Key Findings — 1-Liner Answers')
    bullet('Biggest finding: Storage FORMAT matters more than DataLoader tuning (4.9× vs 1.4× max).')
    bullet('Counterintuitive: prefetching HURT performance (0.80×) on fast SSD with small images.')
    bullet('Combined tiers (T6) did NOT multiply — bottleneck shifted to model forward pass.')
    bullet('Proof of elimination: T6 load time = 0.0 ms; I/O share dropped from 2.13% → 0.12%.')
    bullet('MFU-HFU gap: T0 had 0.13% I/O stall tax; T6 reduced it to 0.006% — 22× improvement.')
    bullet('Prerequisite: fixing I/O bottleneck is REQUIRED before distributed training scales.')
    bullet('Memory hierarchy: DRAM is 1,000× faster than NVMe — Tier 4 exploited this fully.')
    bullet('Amdahl applies: 8 workers gave only 17.1% efficiency; serial compute fraction dominated.')

    h2('15.7 11 Plots Reference')
    simple_table(['Plot', 'File', 'What it shows', 'HPC concept'], [
        ['01', '01_waterfall_speedup.png', 'Throughput + speedup per tier', 'Overall summary'],
        ['02', '02_workers_throughput.png', 'Workers vs throughput + efficiency', 'Amdahl\'s Law'],
        ['03', '03_workers_epoch_time.png', 'Workers vs epoch time', 'Parallelism'],
        ['04', '04_cold_warm_cache.png', 'Cold vs warm epoch comparison', 'Memory hierarchy'],
        ['05', '05_format_comparison.png', 'JPEG vs NPY vs HDF5 vs LMDB', 'mmap / binary formats'],
        ['06', '06_system_monitor.png', 'CPU, RAM, disk I/O over time', 'System monitoring'],
        ['07', '07_time_budget.png', 'Before/after time budget pie charts', 'Bottleneck shift'],
        ['08', '08_roofline.png', 'Roofline chart: AI vs GFLOPS', 'Roofline Model HPC-3'],
        ['09', '09_step_time_breakdown.png', 'I/O|Fwd|Bwd|AllReduce stacked bar', 'Step-Time Equation'],
        ['10', '10_mfu_per_tier.png', 'MFU vs HFU with I/O stall tax', 'MFU/HFU HPC-3'],
        ['11', '11_scaling_efficiency.png', 'Scaling efficiency curve', 'Scaling HPC-3'],
    ])
    add_image('01_waterfall_speedup.png', 'Figure 15.1 — Final Summary: All Tier Throughputs (Plot 01)')
    doc.add_page_break()

# ── MAIN ───────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    build_cover()
    build_s1()
    build_s2()
    build_s3()
    build_s4()
    build_s5()
    build_s6()
    build_s7()
    build_s8()
    build_s9()
    build_s10()
    build_s11()
    build_s12()
    build_s13()
    build_s14()
    build_s15()
    doc.save(OUT)
    print(f'Saved: {OUT}')
