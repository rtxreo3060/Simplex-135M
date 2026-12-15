# Step-by-Step Build Audit, Software Stack & Hugging Face Datasets (`Simplex-135M`)

**Target Model:** ~135M–850M parameter decoder-only SLM built from scratch in PyTorch (start at ~135M, scale up toward hardware limit)  
**Tokenizer:** OpenAI open-source `tiktoken` (`gpt2` / `cl100k_base`)  
**Target Hardware:** Single NVIDIA GeForce RTX 3060 (12 GB VRAM) + Windows 11  
**Project Deadline:** December 2027  
**Audit Date:** December 15, 2026

---

## 1. Local Machine & Environment Audit (Verified)

| Component | Status | Verified Details |
| :--- | :--- | :--- |
| **GPU** | Ready | `NVIDIA GeForce RTX 3060` (12,288 MiB VRAM; ~10.4 GB free at idle) |
| **NVIDIA Driver** | Ready | `621.40` (CUDA UMD `13.5`) |
| **Disk Space (`C:`)** | Ready | `240.79 GB` free |
| **Python & Tools** | Ready | `Python 3.12.10`, `uv 0.13.13`, `git`, `winget` |
| **Virtual Environment (`.venv`)** | Installed | `torch==2.14.1+cu126` (`cuda: True`, `bf16: True`), `tiktoken==0.14.0`, `bitsandbytes==0.51.0` (`AdamW8bit` verified on CUDA), `datasets==5.2.0`, `transformers==5.27.1`, `tokenizers==0.23.3`, `safetensors==0.8.0`, `numpy==2.5.5`, `pyyaml==6.0.5`, `tqdm==4.70.1`, `wandb==0.31.3`, `tensorboard==2.22.0`, `pytest==9.2.0`, `ruff==0.17.7` |

---

## 2. Software Stack Breakdown

### Installed Core Stack (`.venv`)
1. **PyTorch (`torch==2.14.1+cu126`):** Tensor operations, `bfloat16` mixed precision, `F.scaled_dot_product_attention` (FlashAttention/SDPA backend), `torch.utils.checkpoint` (gradient checkpointing), and `torch.ao.quantization` (INT8 dynamic quantization).
2. **OpenAI `tiktoken` (`0.14.0`):** Open-source fast BPE tokenizer from OpenAI (`gpt2` = 50,257 tokens; `cl100k_base` = 100,277 tokens).
3. **8-Bit Optimizer (`bitsandbytes==0.51.0`):** `AdamW8bit` cuts optimizer states from 8 bytes/param to 2 bytes/param, enabling **~615M–857M** parameter training inside 12 GB VRAM.
4. **Hugging Face Data Stack:** `datasets` + `huggingface-hub` + `pyarrow` for streaming and downloading pre-training, SFT, and DPO corpora.
5. **Experiment Tracking:** `tensorboard` (offline local plots) and `wandb` (cloud loss/LR/VRAM curves).
6. **Utilities & Dev Tools:** `numpy` (binary uint16/uint32 token shards), `pyyaml`, `tqdm`, `safetensors`, `pytest`, and `ruff`.

### Optional Additions (Install Only If Needed Later)
- `lm-evaluation-harness` (`lm_eval`) — Zero-shot academic benchmarks (HellaSwag, PIQA, ARC-Easy, GSM8K).
- `llama.cpp` + `cmake` + Visual Studio C++ Build Tools — Only needed if exporting weights to `.gguf` (`Q4_K_M`) outside PyTorch.

### Activate Environment (Windows PowerShell)
```powershell
.\.venv\Scripts\Activate.ps1
```

---

## 3. Verified Hugging Face Datasets Roadmap

### 3.1 Pre-Training Datasets (Base Model)

| Stage | Hugging Face Dataset ID | Config / Subset | Scale & Disk Estimate | License | Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 0 (Smoke Test / Baseline)** | [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) | `default` (`train`) | ~2.1M short stories (~2 GB raw) | `CDLA-Sharing-1.0` / MIT-style open research | Verify training loop, loss curve, and coherent English in hours |
| **Stage 1 (Core Pre-Training)** | [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | `sample-10BT` | 10B tokens (~20–30 GB parquet; streamable) | `odc-by` | High-purity educational web text for general knowledge |
| **Stage 2 (Synthetic Textbooks & Code)** | [`HuggingFaceTB/smollm-corpus`](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | `cosmopedia-v2`, `fineweb-edu-dedup`, `python-edu` | Multi-subset corpus (streamable) | `odc-by` / Apache-2.0 | Synthetic explanations + filtered Python code |
| **Stage 2b (Math & Code Annealing)** | [`HuggingFaceTB/finemath`](https://huggingface.co/datasets/HuggingFaceTB/finemath) & [`HuggingFaceTB/stack-edu`](https://huggingface.co/datasets/HuggingFaceTB/stack-edu) | `finemath-4plus` / language subsets | Tens of billions of tokens (streamable) | `odc-by` | Optional late-stage math and code annealing |

### 3.2 Post-Training Datasets (SFT & DPO Alignment)

| Stage | Hugging Face Dataset ID | Config / Split | Format & Size | Role |
| :--- | :--- | :--- | :--- | :--- |
| **SFT (Primary)** | [`HuggingFaceTB/smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) | `name="all"`, `split="train"` | `messages` (`role`, `content`), ~1M+ dialogues | Multi-turn chat, reasoning, coding, and instruction following |
| **SFT (Lightweight Alt)** | [`tatsu-lab/alpaca`](https://huggingface.co/datasets/tatsu-lab/alpaca) / [`OpenAssistant/oasst1`](https://huggingface.co/datasets/OpenAssistant/oasst1) | `train` | 52K instruction rows / human chat trees | Faster SFT experiments under tight deadlines |
| **DPO (Alignment)** | [`HuggingFaceH4/ultrafeedback_binarized`](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) | `split="train_prefs"` (`test_prefs` eval) | ~61,135 pairs (`prompt`, `chosen`, `rejected`) | Preference alignment without PPO / reward model overhead |
| **DPO (Alt)** | [`argilla/ultrafeedback-binarized-preferences`](https://huggingface.co/datasets/argilla/ultrafeedback-binarized-preferences) | `train` | Curated preference pairs | Alternative DPO preference source |

---

## 4. Step-by-Step Build Blueprint (From Scratch)

1. **Step 1 — Tokenizer & Binary Data Shards:**
   - Use `tiktoken` (`gpt2` with `50,257` tokens fits in `uint16`; `cl100k_base` with `100,277` tokens requires `uint32` since `uint16` maxes out at `65,535`).
   - Stream `roneneldan/TinyStories` or `HuggingFaceFW/fineweb-edu` (`sample-10BT`) and write memmapped binary `.bin` shards.
2. **Step 2 — Model Architecture (~125M–150M Params in Pure PyTorch):**
   - Implement `RMSNorm`, Rotary Position Embeddings (`RoPE`), `GroupedQueryAttention` (via `F.scaled_dot_product_attention`), `SwiGLU`, weight-tied embeddings, and gradient checkpointing.
   - Verify parameter count (~135M) and forward/backward VRAM (<4 GB with `bfloat16`, `batch_size=4`, `seq_len=1024`).
3. **Step 3 — Pre-Training Loop (RTX 3060 12 GB):**
   - Train with `torch.amp.autocast("cuda", dtype=torch.bfloat16)`, AdamW (`beta1=0.9, beta2=0.95`), cosine LR warmup/decay, gradient accumulation, validation loss logging, and checkpoint resume.
   - Start with a 100M–300M token run (~2–6 hours) for fast iteration before scaling.
4. **Step 4 — Post-Training (SFT + DPO):**
   - Format chat turns from `HuggingFaceTB/smoltalk` with assistant-only loss masking (`-100` on prompt tokens) for SFT.
   - Align with DPO on `HuggingFaceH4/ultrafeedback_binarized` (`train_prefs`).
5. **Step 5 — Quantization, Evaluation & Terminal CLI:**
   - Quantize weights (e.g., `torch.ao.quantization.quantize_dynamic` to INT8, or export GGUF `Q4_K_M` for `llama.cpp`).
   - Benchmark Base vs. SFT vs. DPO vs. Quantized on held-out perplexity and build your interactive terminal chat script.
