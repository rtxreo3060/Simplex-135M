# Step-by-Step Build Audit, Software Stack & Hugging Face Datasets (`Simplex-135M`)

**Target Model:** ~134.5M parameter decoder-only SLM (`Simplex-135M`)  
**Target Hardware:** Single NVIDIA GeForce RTX 3060 (12 GB VRAM) + Windows 11  
**Audit Date:** December 15, 2026

---

## 1. Local Machine & Environment Audit

Measured directly on this workstation:

| Component | Current Status | Notes |
| :--- | :--- | :--- |
| **GPU** | `NVIDIA GeForce RTX 3060` (12,288 MiB VRAM) | ~1,583 MiB used by desktop/browsers (~10.4 GB free; close heavy browser tabs before training) |
| **NVIDIA Driver** | `621.40` (CUDA UMD `13.5`) | Ready for CUDA-enabled PyTorch |
| **Disk Space (`C:`)** | `240.79 GB` free (`234.98 GB` used) | Sufficient for datasets (~5–35 GB) and checkpoints (~540 MB each) |
| **Python** | `Python 3.12.10` (`pip 25.0.1`) | Global Python has **no** ML packages installed yet |
| **Package / System Tools** | `git`, `uv`, `winget` installed | `cmake` and `ollama` are **not** installed |
| **Virtual Environment** | Missing (`.venv` not created yet) | Must create `.venv` and install CUDA PyTorch + project deps |

---

## 2. Required Software Stack

### 2.1 Core Stack (Required for Building, Pre-Training, Post-Training & INT8 Terminal Chat)
1. **Python Virtual Environment Manager:** `uv` (already installed) or `python -m venv`
2. **PyTorch with CUDA (2.3+):** Provides `bfloat16` mixed precision, `torch.nn.functional.scaled_dot_product_attention` (FlashAttention/SDPA backend), gradient checkpointing, and `torch.ao.quantization` (INT8 dynamic quantization).
3. **Hugging Face Ecosystem:**
   - `transformers` — BPE tokenizer loading (`HuggingFaceTB/SmolLM2-135M`, `vocab_size=49152`)
   - `datasets` — Streaming/downloading Hugging Face pre-training, SFT, and DPO datasets
   - `tokenizers` — Fast Rust-backed tokenization
   - `huggingface_hub` — Dataset caching/auth if needed
4. **Utilities & Config:** `numpy`, `pyyaml`, `tqdm`
5. **Testing & Quality:** `pytest`, `ruff`
6. **Experiment Tracking (Optional):** `wandb` or TensorBoard (`tensorboard`)

### 2.2 Optional Stack (For GGUF `Q4_K_M` Export & Benchmarking)
- **Evaluation:** `lm-evaluation-harness` (`lm_eval`) for academic benchmarks (HellaSwag, ARC-Easy, PIQA, GSM8K, MMLU).
- **GGUF / C++ Runtime (Optional):** `llama.cpp` + `cmake` + Visual Studio Build Tools (only needed if converting to `.gguf` for `llama-cli` / `ollama`; built-in PyTorch INT8 works in Python without C++ compilation).

### Setup Commands (Windows PowerShell)
```powershell
# 1. Create and activate virtual environment using uv (fast) or python -m venv
uv venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install CUDA-enabled PyTorch (check https://pytorch.org/get-started/locally/ for latest cu124/cu126 wheel)
uv pip install torch --index-url https://download.pytorch.org/whl/cu124

# 3. Install Simplex-135M and dev dependencies
uv pip install -e ".[dev]"

# 4. Verify CUDA + ~134.5M parameter count
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pytest
```

---

## 3. Verified Hugging Face Datasets Roadmap

### 3.1 Pre-Training Datasets (Base Model)

| Stage | Hugging Face Dataset ID | Config / Subset | Scale & Disk Estimate | License | Role in `Simplex-135M` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 0 (Smoke Test / Baseline)** | [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) | `default` (`train`) | ~2.1M short stories (~2 GB raw) | `CDLA-Sharing-1.0` / MIT-style open research | Verify full PyTorch pre-training loop, loss curve, and coherent generation in hours |
| **Stage 1 (Core Pre-Training)** | [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | `sample-10BT` | 10B tokens (~20–30 GB parquet; streamable) | `odc-by` | High-purity educational web text for factual knowledge and reasoning |
| **Stage 2 (Synthetic Textbooks & Code)** | [`HuggingFaceTB/smollm-corpus`](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | `cosmopedia-v2`, `fineweb-edu-dedup`, `python-edu` | Multi-subset corpus (streamable) | `odc-by` / Apache-2.0 | Diverse synthetic explanations + clean Python code |
| **Stage 2b (Math & Code Annealing)** | [`HuggingFaceTB/finemath`](https://huggingface.co/datasets/HuggingFaceTB/finemath) & [`HuggingFaceTB/stack-edu`](https://huggingface.co/datasets/HuggingFaceTB/stack-edu) | `finemath-4plus` / language subsets | Tens of billions of tokens (streamable subset) | `odc-by` | Optional late-stage annealing mixture for math and code |

### 3.2 Post-Training Datasets (SFT & DPO Alignment)

| Stage | Hugging Face Dataset ID | Config / Split | Format & Size | Role in `Simplex-135M` |
| :--- | :--- | :--- | :--- | :--- |
| **SFT (Primary)** | [`HuggingFaceTB/smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) | `name="all"`, `split="train"` | `messages` (`role`, `content`), ~1M+ dialogues (slice e.g. `train[:50000]`) | Multi-turn chat, reasoning, coding, and instruction following |
| **SFT (Lightweight Alt)** | [`tatsu-lab/alpaca`](https://huggingface.co/datasets/tatsu-lab/alpaca) / [`OpenAssistant/oasst1`](https://huggingface.co/datasets/OpenAssistant/oasst1) | `train` | 52K instruction rows / human chat trees | Faster SFT experiments if time-constrained |
| **DPO (Alignment)** | [`HuggingFaceH4/ultrafeedback_binarized`](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) | `split="train_prefs"` (`test_prefs` eval) | ~61,135 pairs (`prompt`, `chosen`, `rejected` chat lists) | Align helpfulness and reduce hallucinations via DPO |
| **DPO (Alt)** | [`argilla/ultrafeedback-binarized-preferences`](https://huggingface.co/datasets/argilla/ultrafeedback-binarized-preferences) | `train` | Curated preference pairs | Alternative DPO preference source |

---

## 4. Step-by-Step Build & Execution Audit

### Step 1 — Environment & Smoke Tests
- Create `.venv`, install CUDA PyTorch and `pip install -e ".[dev]"`.
- Run `pytest` to confirm `SimplexForCausalLM` builds **~134.5M parameters** and passes forward/KV-cache generation shape tests (`tests/test_model.py`).

### Step 2 — Tokenization & Binary Sharding (`scripts/prepare_data.py`)
- Start with `--streaming` on `roneneldan/TinyStories` (e.g., `--max-tokens 100000000`) to produce `data/pretrain/shard_*.bin` in minutes.
- Next, prepare a larger `HuggingFaceFW/fineweb-edu` (`--name sample-10BT --streaming --max-tokens 1000000000`) mixture for general capabilities.

### Step 3 — Base Pre-Training on RTX 3060 12 GB (`scripts/train_pretrain.py`)
- Uses `bfloat16` autocast, PyTorch SDPA (`F.scaled_dot_product_attention`), gradient checkpointing, AdamW (`beta1=0.9, beta2=0.95`), cosine LR decay with warmup, and gradient accumulation (`4 * 64 * 1024 = 262,144` tokens/step).
- **Compute Budget Note for Dec 18 Deadline:** Full Chinchilla-optimal training (~2.7B tokens = ~10,000 steps) takes ~40–60 hours on a single RTX 3060 12 GB. For fast capstone iteration, validate first on **100M–300M tokens** (~400–1,200 steps, ~2–6 hours), then scale up if GPU time permits.

### Step 4 — Supervised Fine-Tuning (`scripts/train_sft.py`)
- Fine-tune the pre-trained `checkpoints/pretrain/latest.pt` on `HuggingFaceTB/smoltalk` (`all`, `train[:50000]`) using `configs/sft.yaml`.

### Step 5 — Preference Alignment via DPO (`scripts/train_dpo.py`)
- Align `checkpoints/sft/latest.pt` on `HuggingFaceH4/ultrafeedback_binarized` (`train_prefs[:20000]`) using `configs/dpo.yaml`.

### Step 6 — Quantization & Local Terminal Inference (`scripts/quantize.py`, `scripts/chat_cli.py`)
- Quantize FP16/BF16 weights (~270 MB on disk / ~540 MB FP32) to dynamic INT8 (`scripts/quantize.py`) and run interactive local generation in the terminal (`scripts/chat_cli.py --quantized --checkpoint checkpoints/simplex-135m-int8.pt`).

---

## 5. Codebase Audit: What Is Ready vs. Recommended Improvements

### Ready Today
- Pure PyTorch ~134.5M deep-and-thin GQA + SwiGLU + RoPE + RMSNorm + weight-tied model (`src/simplex/model.py`).
- Streaming Hugging Face shard writer (`scripts/prepare_data.py`), pre-training loop (`scripts/train_pretrain.py`), SFT (`scripts/train_sft.py`), DPO (`scripts/train_dpo.py`), dynamic INT8 quantization (`scripts/quantize.py`), and terminal chat (`scripts/chat_cli.py`).
- Verified Hugging Face dataset IDs and configs in `configs/sft.yaml` and `configs/dpo.yaml`.

### Recommended Next Engineering Upgrades (Before Final Evaluation)
1. **Validation Loss & Perplexity Logging (`scripts/train_pretrain.py`):** `eval_interval: 250` is defined in `configs/pretrain_3060.yaml`, but `train_pretrain.py` does not yet evaluate held-out validation shards (`val_*.bin`) or log perplexity curves.
2. **Checkpoint Resume Support (`scripts/train_pretrain.py`):** Add a `--resume` flag to reload `step`, `model_state_dict`, and `optimizer_state_dict` after interruptions.
3. **Assistant-Only Loss Masking (`scripts/train_sft.py` & `scripts/train_dpo.py`):** Currently SFT and DPO compute loss over all tokens in the formatted conversation; masking user/system prompt tokens (`label = -100`) focuses gradients purely on assistant responses.
4. **Quantitative Benchmark Script (`scripts/eval.py`):** Add validation perplexity + `lm-evaluation-harness` integration (e.g., HellaSwag, PIQA, ARC-Easy) to produce tables/plots comparing Base vs. SFT vs. DPO vs. INT8 Quantized for your capstone report.
