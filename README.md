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

## Academic References

For full summaries, methodology comparisons, and dataset breakdowns, see [`docs/literature_review.md`](docs/literature_review.md).

| Paper | Focus | Links |
| :--- | :--- | :--- |
| **SmolLM2** (Allal et al., 2025) | 135M–1.7B data-centric pre-training, SFT & DPO | [Google Scholar](https://scholar.google.com/scholar?q=SmolLM2+When+Smol+Goes+Big+2502.02737) · [arXiv](https://arxiv.org/abs/2502.02737) |
| **MobileLLM** (Liu et al., ICML 2024) | 125M deep-and-thin + tied embeddings + GQA | [Google Scholar](https://scholar.google.com/scholar?q=MobileLLM+Optimizing+Sub-billion+Parameter+Language+Models+2402.14905) · [arXiv](https://arxiv.org/abs/2402.14905) |
| **MobileLLM-R1** (Zhao et al., ICLR 2026) | 140M/360M/950M open sub-billion reasoning recipe | [Google Scholar](https://scholar.google.com/scholar?q=MobileLLM-R1+Exploring+the+Limits+of+Sub-Billion+Language+Model+Reasoners+2509.24945) · [arXiv](https://arxiv.org/abs/2509.24945) |
| **TinyLlama** (Zhang et al., 2024) | Open PyTorch Llama-2 pre-training + SlimPajama/Code | [Google Scholar](https://scholar.google.com/scholar?q=TinyLlama+An+Open-Source+Small+Language+Model+2401.02385) · [arXiv](https://arxiv.org/abs/2401.02385) |
| **TinyStories** (Eldan & Li, 2023) | Synthetic story corpus for small model baselines | [Google Scholar](https://scholar.google.com/scholar?q=TinyStories+How+Small+Can+Language+Models+Be+2305.07759) · [arXiv](https://arxiv.org/abs/2305.07759) |
| **SLM Survey & Measurements** (Lu et al., 2024) | Survey of 70+ SLMs (100M–5B) & runtime metrics | [Google Scholar](https://scholar.google.com/scholar?q=Small+Language+Models+Survey+Measurements+and+Insights+2409.15790) · [arXiv](https://arxiv.org/abs/2409.15790) |
| **A Survey of Small Language Models** (Nguyen et al., 2024) | Taxonomy of SLM architectures, pruning & quantization | [Google Scholar](https://scholar.google.com/scholar?q=A+Survey+of+Small+Language+Models+2410.20011) · [arXiv](https://arxiv.org/abs/2410.20011) |
| **FineWeb & FineWeb-Edu** (Penedo et al., 2024) | Filtered educational web corpus (1.3T tokens) | [Google Scholar](https://scholar.google.com/scholar?q=The+FineWeb+Datasets+Decanting+the+Web+2406.17557) · [arXiv](https://arxiv.org/abs/2406.17557) |
| **DPO** (Rafailov et al., NeurIPS 2023) | Reward-model-free preference alignment | [Google Scholar](https://scholar.google.com/scholar?q=Direct+Preference+Optimization+Your+Language+Model+is+Secretly+a+Reward+Model+2305.18290) · [arXiv](https://arxiv.org/abs/2305.18290) |
| **FlashAttention-2** (Dao, 2023) | IO-aware exact attention for low-VRAM training | [Google Scholar](https://scholar.google.com/scholar?q=FlashAttention-2+Faster+Attention+with+Better+Parallelism+2307.08691) · [arXiv](https://arxiv.org/abs/2307.08691) |
| **QLoRA** (Dettmers et al., 2023) | 4-bit NF4 & memory-efficient fine-tuning | [Google Scholar](https://scholar.google.com/scholar?q=QLoRA+Efficient+Finetuning+of+Quantized+LLMs+2305.14314) · [arXiv](https://arxiv.org/abs/2305.14314) |
| **AWQ** (Lin et al., MLSys 2024) | Activation-aware low-bit weight quantization | [Google Scholar](https://scholar.google.com/scholar?q=AWQ+Activation-aware+Weight+Quantization+2306.00978) · [arXiv](https://arxiv.org/abs/2306.00978) |
| **BitNet b1.58** (Ma et al., 2024) | Ternary $\{-1, 0, 1\}$ 1.58-bit LLM quantization | [Google Scholar](https://scholar.google.com/scholar?q=The+Era+of+1-bit+LLMs+2402.17764) · [arXiv](https://arxiv.org/abs/2402.17764) |
| **BitNet b1.58 2B4T** (Microsoft, 2025) | Native 1.58-bit pre-training technical report | [Google Scholar](https://scholar.google.com/scholar?q=BitNet+b1.58+2B4T+Technical+Report+2504.12285) · [arXiv](https://arxiv.org/abs/2504.12285) |

---

## License

Licensed under the [Apache License 2.0](LICENSE).
