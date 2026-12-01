# AI Research Lab — Lesson 7: Low-Precision Inference & Benchmarking

An inference-only benchmarking suite comparing **FP32**, **FP16**, and optional **bitsandbytes INT8 / NF4 4-bit** precision modes for `Qwen/Qwen2.5-0.5B-Instruct` with a trained LoRA adapter (`results/rl_adapter`, `results/dpo_adapter`, or `none`) on Windows CUDA GPUs (RTX 3050 6 GB).

> See [README_LESSON_7.md](README_LESSON_7.md) for measurement methodology and interpretation caveats.

## Key Features

- **Process-Isolated Benchmarking (`benchmark_inference.py`, `benchmark_worker.py`)**: Runs each precision mode in a fresh sequential subprocess so CUDA memory allocations and load times are measured cleanly without cross-mode contamination.
- **Controlled Latency & Memory Metrics**: Uses greedy decoding with 48 forced generated tokens, 1 warmup run, and 3 timed repeats, reporting:
  - Model load time
  - Median end-to-end latency (prompt + generation)
  - Aggregate generated tokens per second
  - Peak PyTorch-allocated CUDA memory
- **Graceful Quantization Handling**: Supports `fp32` and `fp16` out of the box, plus `int8` (`load_in_8bit`) and `nf4` (`load_in_4bit=True`, `bnb_4bit_quant_type='nf4'`) via `BitsAndBytesConfig`, recording per-mode errors without aborting the remaining modes.
- **Offline Unit Tests (`test_lesson7.py`)**: Verifies benchmarking helpers without requiring GPU quantization runs.

## Project Structure

```text
.
├── benchmark_inference.py   # Orchestrates fresh subprocess runs & saves comparison CSV/JSON
├── benchmark_worker.py      # Single-mode inference worker (FP32, FP16, INT8, NF4)
├── test_lesson7.py          # Offline unit tests for Lesson 7 utilities
├── README_LESSON_7.md       # Detailed benchmarking guide & analysis notes
└── .gitignore
```

## Setup & Usage

Copy `benchmark_worker.py`, `benchmark_inference.py`, and `test_lesson7.py` into an existing Lesson 2–6 workspace containing `.venv/` and `results/rl_adapter/`.

### 1. Verify Environment & Offline Tests

```powershell
.\.venv\Scripts\python.exe -c "import torch,transformers,peft; print('GPU:',torch.cuda.get_device_name(0)); print('PyTorch CUDA:',torch.version.cuda); print('Transformers:',transformers.__version__)"
.\.venv\Scripts\python.exe test_lesson7.py
```

### 2. Benchmark FP16 vs. FP32

```powershell
.\.venv\Scripts\python.exe benchmark_inference.py --modes fp16 fp32
```

### 3. Optional: Benchmark INT8 & NF4 (requires `bitsandbytes`)

```powershell
.\.venv\Scripts\python.exe -m pip install -U bitsandbytes
.\.venv\Scripts\python.exe benchmark_inference.py --modes fp16 int8 nf4
```

To benchmark a different adapter or base model only:

```powershell
.\.venv\Scripts\python.exe benchmark_inference.py --modes fp16 fp32 --adapter results/dpo_adapter
```

Results are written to `results/lesson7_inference/` (`fp16.json`, `fp32.json`, `comparison.csv`, `comparison.json`).

## References

- [Hugging Face Transformers bitsandbytes Quantization](https://huggingface.co/docs/transformers/quantization/bitsandbytes)
- [bitsandbytes Installation Guide](https://huggingface.co/docs/bitsandbytes/installation)
