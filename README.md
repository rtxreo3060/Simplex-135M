# Simplex-135M

A **~125M–150M parameter Small Language Model (SLM)** built, pre-trained, post-trained (SFT + DPO), and quantized from scratch in PyTorch—engineered to train on a **single NVIDIA RTX 3060 (12 GB VRAM)** and run quantized locally in the terminal.

> Developed as a B.Tech CSE Capstone Project.
> - Academic literature survey & citations: [`docs/literature_review.md`](docs/literature_review.md)
> - Step-by-step build audit, software stack & Hugging Face datasets: [`docs/step_by_step_audit.md`](docs/step_by_step_audit.md)

---

## Target Design Specifications (~135M Parameters)

Informed by **MobileLLM** (*arXiv:2402.14905*), **MobileLLM-R1** (*arXiv:2509.24945*), and **SmolLM2** (*arXiv:2502.02737*), `Simplex-135M` targets a **deep-and-thin** decoder-only Transformer design:

| Component | Target Choice | Notes |
| :--- | :--- | :--- |
| Architecture | Decoder-only Transformer | Deep-and-thin layout for sub-billion capacity |
| Attention | Grouped-Query Attention (GQA) + RoPE | Memory-efficient KV cache & positional encoding |
| Feed-Forward / Norm | SwiGLU + Pre-RMSNorm | Modern Llama/MobileLLM standard |
| Tokenizer | OpenAI `tiktoken` | Open-source BPE tokenizer (`gpt2` / `cl100k_base`) |
| Embeddings | Weight-tied input & LM head | Saves ~15–20% parameter budget |
| Training Precision | `bfloat16` AMP + SDPA + Grad Checkpointing | Fits comfortably within 12 GB VRAM on RTX 3060 |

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
