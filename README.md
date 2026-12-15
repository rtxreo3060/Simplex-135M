# Simplex-135M

A **~135M parameter Small Language Model (SLM)** built, pre-trained, post-trained (SFT + DPO), and quantized from scratch in PyTorch—engineered to train on a **single NVIDIA RTX 3060 (12 GB VRAM)** and run quantized locally in the terminal.

> Developed as a B.Tech CSE Capstone Project. See [`docs/literature_review.md`](docs/literature_review.md) for the academic literature survey backing the architecture, training recipe, datasets, and compression strategy.

---

## Architecture Highlights (~134.5M Parameters)

Informed by **MobileLLM** (*arXiv:2402.14905*), **MobileLLM-R1** (*arXiv:2509.24945*), and **SmolLM2** (*arXiv:2502.02737*), `Simplex-135M` uses a **deep-and-thin** decoder-only Transformer design:

| Hyperparameter | Value | Notes |
| :--- | :--- | :--- |
| Layers (`num_hidden_layers`) | `30` | Deep-and-thin layout for sub-billion capacity |
| Hidden Size (`hidden_size`) | `576` | Compact residual stream |
| MLP Intermediate (`intermediate_size`) | `1536` | SwiGLU gated feed-forward network |
| Query Heads (`num_attention_heads`) | `9` | `head_dim = 64` |
| KV Heads (`num_key_value_heads`) | `3` | 3:1 Grouped-Query Attention (GQA) |
| Positional Encoding | RoPE (`theta = 10000.0`) | Rotary Position Embeddings |
| Normalization | RMSNorm (`eps = 1e-5`) | Pre-normalization |
| Vocabulary Size | `49,152` | Weight-tied input embeddings & LM head |
| Context Length | `2048` | Scalable during long-context stage |

---

## Project Structure

```text
Simplex-135M/
├── configs/
│   ├── model_135m.yaml        # ~135M deep-and-thin Transformer architecture config
│   ├── pretrain_3060.yaml     # Single RTX 3060 12GB pre-training hyperparameters
│   ├── sft.yaml               # Supervised Fine-Tuning (SFT) config
│   └── dpo.yaml               # Direct Preference Optimization (DPO) config
├── docs/
│   └── literature_review.md   # Academic literature review (Google Scholar / arXiv papers)
├── scripts/
│   ├── prepare_data.py        # Tokenization & binary shard writer (TinyStories / FineWeb-Edu)
│   ├── train_pretrain.py      # Causal LM pre-training loop (SDPA, BF16/FP16 AMP, grad checkpointing)
│   ├── train_sft.py           # Chat/instruction Supervised Fine-Tuning
│   ├── train_dpo.py           # Direct Preference Optimization alignment
│   ├── quantize.py            # Dynamic INT8 / weight-only quantization export
│   └── chat_cli.py            # Interactive terminal chat & streaming inference
├── src/simplex/
│   ├── config.py              # YAML configuration dataclasses
│   ├── model.py               # Pure PyTorch Simplex-135M Transformer implementation
│   └── tokenizer.py           # Tokenizer helper utilities
└── tests/
    └── test_model.py          # Parameter count & forward-pass verification tests
```

---

## Quickstart

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

# 2. Install PyTorch (CUDA 12.x) and project dependencies
pip install -e ".[dev]"

# 3. Verify model architecture & ~135M parameter count
pytest
```

### Training & Inference Pipeline

1. **Data Preparation:** Tokenize *TinyStories* (fast baseline) or *FineWeb-Edu* into uint16 binary shards (`scripts/prepare_data.py`).
2. **Pre-Training (RTX 3060 12 GB):** Train from scratch with mixed precision (`bfloat16`/`float16`), `F.scaled_dot_product_attention`, gradient checkpointing, and gradient accumulation (`scripts/train_pretrain.py`).
3. **Post-Training:**
   * **SFT** on instruction/chat datasets (`scripts/train_sft.py`)
   * **DPO** alignment on preference pairs (`scripts/train_dpo.py`)
4. **Quantization & Terminal Inference:** Quantize checkpoint (`scripts/quantize.py`) and chat locally in the terminal (`scripts/chat_cli.py`).

---

## License

Licensed under the [Apache License 2.0](LICENSE).
