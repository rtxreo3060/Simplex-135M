# Literature Review

Reading notes on sub-billion language models (`135M` to `857M`), training data mixes, single-GPU memory tricks, and post-training (SFT/DPO) for my B.Tech CSE capstone on a single RTX 3060 (12 GB VRAM).

---

## 1. Main Takeaways

Across the 2023-2026 sub-billion model papers I reviewed (SmolLM2-135M, MobileLLM-125M, MobileLLM-R1-140M, TinyLlama), three patterns keep showing up:

1. **Data quality matters more than raw crawl size.** Filtered educational corpora (`FineWeb-Edu`), synthetic textbooks (`Cosmopedia`), short stories (`TinyStories`), and cleaned math/code datasets teach coherent text much faster than unfiltered Common Crawl.
2. **Deep-and-thin decoder layouts beat wide-and-shallow ones below 1B params.** Using more layers with a narrower hidden dimension, Grouped-Query Attention (GQA), SwiGLU, RMSNorm, RoPE, and tied embeddings gets more out of a small parameter budget and reduces KV-cache memory.
3. **SFT + DPO works on a single 12 GB GPU.** Supervised fine-tuning followed by Direct Preference Optimization improves chat behavior and alignment without training a separate reward model or running PPO.

---

## 2. Papers Reviewed

| Paper | Year | Scale | Main idea used in this project |
| :--- | :---: | :---: | :--- |
| **SmolLM2** (`arXiv:2502.02737`) | 2025 | 135M - 1.7B | Multi-stage data mixing + SFT (`SmolTalk`) + DPO (`UltraFeedback`) |
| **MobileLLM** (`arXiv:2402.14905`) | 2024 | 125M, 350M | Deep-and-thin layout, tied input/output embeddings, GQA, SwiGLU |
| **MobileLLM-R1** (`arXiv:2509.24945`) | 2026 | 140M - 950M | 576 hidden dim / 9 Q / 3 KV head layout and staged specialization |
| **TinyLlama** (`arXiv:2401.02385`) | 2024 | 1.1B | Llama-style PyTorch stack + FlashAttention + natural language/code mix |
| **TinyStories** (`arXiv:2305.07759`) | 2023 | 1M - 33M | Fast sanity-check dataset for verifying the training loop |
| **FineWeb / FineWeb-Edu** (`arXiv:2406.17557`) | 2024 | Dataset | Educational-quality filtered web text (`sample-10BT` fits single-GPU work) |
| **DPO** (`arXiv:2305.18290`) | 2023 | Method | Binary cross-entropy preference tuning without a reward model |
| **FlashAttention-2** (`arXiv:2307.08691`) | 2023 | Systems | Tiled exact attention (`F.scaled_dot_product_attention`) to save VRAM |
| **QLoRA** (`arXiv:2305.14314`) | 2023 | Method | Low-bit fine-tuning / paged memory ideas for tight VRAM budgets |
| **AWQ** (`arXiv:2306.00978`) | 2024 | Compression | Activation-aware low-bit quantization reference |
| **BitNet b1.58** (`arXiv:2402.17764`, `2504.12285`) | 2024-2025 | Compression | Ternary `{-1, 0, 1}` weights (background reading for low-bit ablation) |
| **SLM Surveys** (`arXiv:2409.15790`, `2410.20011`) | 2024 | 100M - 5B | Broader comparison across open small models and hardware metrics |

---

## 3. Paper Notes

### Architecture, Pre-Training, and Data

1. **SmolLM2 (Allal et al., 2025, `arXiv:2502.02737`)**  
   Covers 135M, 360M, and 1.7B GQA decoders trained with multi-stage data mixes (up-weighting math and code later on). Their post-training uses `SmolTalk` for SFT (2 epochs, LR `3e-4`) and `UltraFeedback` for DPO (2 epochs, LR `1e-6`, `beta = 0.5`). This is the closest overall blueprint for `Simplex-135M`.

2. **MobileLLM (Liu et al., ICML 2024, `arXiv:2402.14905`)**  
   Shows that at ~125M parameters, stacking more thinner layers with tied input/LM-head embeddings, GQA, and SwiGLU beats wider shallow transformers (+2.7% on zero-shot commonsense tasks). That directly motivated our 30-layer, 576-dim `135M` config.

3. **MobileLLM-R1 (Zhao et al., ICLR 2026, `arXiv:2509.24945`)**  
   Uses a 140M setup (hidden dim 576, 9 query heads, 3 KV heads) and shows that curated mid-training and post-training mixes improve reasoning without needing 10T+ tokens.

4. **TinyLlama (Zhang et al., 2024, `arXiv:2401.02385`)**  
   Clean open PyTorch implementation of the Llama-2 block (RoPE, RMSNorm, SwiGLU, GQA) with FlashAttention-2, mixing natural language (`SlimPajama`) and code (`Starcoderdata`) at roughly 7:3.

5. **TinyStories (Eldan & Li, 2023, `arXiv:2305.07759`)**  
   Synthetic short stories written in simple English. Even small models learn coherent grammar on it quickly, so I used it as Stage 0 to verify the loss curve, checkpointing, and generation code before spending GPU hours on web text.

6. **FineWeb & FineWeb-Edu (Penedo et al., 2024, `arXiv:2406.17557`)**  
   Documents how deduplication plus a Llama-3-70B quality classifier filters Common Crawl into `FineWeb-Edu` (1.3T tokens). The `sample-10BT` subset is easy to stream on a single PC.

7. **SLM Surveys (Lu et al., `arXiv:2409.15790`; Nguyen et al., `arXiv:2410.20011`, 2024)**  
   Useful background references covering ~70 open models from 100M to 5B parameters, latency/memory tradeoffs, and post-training/compression methods for the capstone report.

### Single-GPU Optimization, Post-Training, and Compression

8. **DPO (Rafailov et al., NeurIPS 2023, `arXiv:2305.18290`)**  
   Replaces PPO and a separate reward model with a direct binary cross-entropy loss on `(prompt, chosen, rejected)` pairs. By precomputing the frozen reference model's log-probabilities, full-parameter DPO fits on a single 12 GB GPU.

9. **FlashAttention-2 (Dao, 2023, `arXiv:2307.08691`)**  
   Computes exact attention in tiles without storing the full `N x N` attention matrix in VRAM. PyTorch exposes this through `torch.nn.functional.scaled_dot_product_attention`, which keeps 1024-token training within 12 GB.

10. **QLoRA (Dettmers et al., 2023, `arXiv:2305.14314`)**  
    Introduces 4-bit NormalFloat (`NF4`), double quantization, and paged optimizers for memory-limited fine-tuning. Relevant if I run 4-bit/8-bit GPU ablations later.

11. **AWQ (Lin et al., MLSys 2024, `arXiv:2306.00978`)**  
    Shows that protecting ~1% of high-activation weight channels keeps 4-bit quantization close to FP16 perplexity.

12. **BitNet b1.58 (Ma et al., 2024, `arXiv:2402.17764`; Microsoft Research, 2025, `arXiv:2504.12285`)**  
    Trains weights constrained to `{-1, 0, 1}` from scratch. Good context for extreme quantization, though my main target stays native `bfloat16` on CUDA.

---

## 4. How This Maps to My Setup (RTX 3060 12 GB)

- **Two model scales:** Start with `135M` (30 layers, dim 576, 9 Q / 3 KV heads, tied `50,304` vocab) to debug pre-training, SFT, and DPO fast (~9,500 tok/s), then scale the same code to `857M` (32 layers, dim 1536, 24 Q / 4 KV heads) using `bfloat16`, `AdamW8bit`, chunked cross-entropy, and gradient checkpointing.
- **6-dataset pre-training mix (~1.064B train tokens):** Combines `FineWeb-Edu` (~46.5%), `FinePDFs-Edu` (~14.0%), `Cosmopedia-v2` (~13.9%), `CodeParrot-Clean` (~9.3%, since `Stack-Edu` and `Python-Edu` only distribute `blob_id` metadata on HF), `TinyStories` (~9.3%), and `FineMath-4plus` (~7.0%).
- **Post-training:** Full-parameter SFT on 100K-200K `SmolTalk` dialogues (`-100` mask on non-assistant tokens), followed by DPO on `UltraFeedback` (~60K pairs) using cached reference log-probs so `857M` fits in 12 GB VRAM too.
- **Evaluation:** Native `bfloat16` CUDA inference, per-domain validation perplexity, GPU `tok/s` and VRAM, plus optional `lm-evaluation-harness` (`HellaSwag`, `PIQA`, `ARC-Easy`) and `bitsandbytes` 4-bit/8-bit ablation checks.

---

## 5. References

1. **SmolLM2 (2025)** - Allal, L. B., Lozhkov, A., Bakouch, E., Blázquez, G. M., Penedo, G., Tunstall, L., von Werra, L., Wolf, T., et al. *"SmolLM2: When Smol Goes Big - Data-Centric Training of a Small Language Model."* `arXiv:2502.02737`.  
   [Google Scholar](https://scholar.google.com/scholar?q=SmolLM2+When+Smol+Goes+Big+2502.02737) | [arXiv](https://arxiv.org/abs/2502.02737)
2. **MobileLLM (ICML 2024)** - Liu, Z., Zhao, C., Iandola, F. N., Lai, C., Tian, Y., Fedorov, I., Xiong, Y., Chang, E., Shi, Y., Krishnamoorthi, R., Lai, L., & Chandra, V. *"MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases."* ICML 2024 (`arXiv:2402.14905`).  
   [Google Scholar](https://scholar.google.com/scholar?q=MobileLLM+Optimizing+Sub-billion+Parameter+Language+Models+2402.14905) | [arXiv](https://arxiv.org/abs/2402.14905)
3. **MobileLLM-R1 (ICLR 2026)** - Zhao, C., Chang, E., Liu, Z., Chang, C.-J., Wen, W., Lai, C., Cao, S., Tian, Y., Krishnamoorthi, R., Shi, Y., & Chandra, V. *"MobileLLM-R1: Exploring the Limits of Sub-Billion Language Model Reasoners with Open Training Recipes."* ICLR 2026 (`arXiv:2509.24945`).  
   [Google Scholar](https://scholar.google.com/scholar?q=MobileLLM-R1+Exploring+the+Limits+of+Sub-Billion+Language+Model+Reasoners+2509.24945) | [arXiv](https://arxiv.org/abs/2509.24945)
4. **TinyLlama (2024)** - Zhang, P., Zeng, G., Wang, T., & Lu, W. *"TinyLlama: An Open-Source Small Language Model."* `arXiv:2401.02385`.  
   [Google Scholar](https://scholar.google.com/scholar?q=TinyLlama+An+Open-Source+Small+Language+Model+2401.02385) | [arXiv](https://arxiv.org/abs/2401.02385)
5. **TinyStories (2023)** - Eldan, R., & Li, Y. *"TinyStories: How Small Can Language Models Be and Still Speak Coherent English?"* `arXiv:2305.07759`.  
   [Google Scholar](https://scholar.google.com/scholar?q=TinyStories+How+Small+Can+Language+Models+Be+2305.07759) | [arXiv](https://arxiv.org/abs/2305.07759)
6. **SLM Survey & Measurements (2024)** - Lu, Z., Li, X., Cai, D., Yi, R., Liu, F., Zhang, X., Lane, N. D., & Xu, M. *"Small Language Models: Survey, Measurements, and Insights."* `arXiv:2409.15790`.  
   [Google Scholar](https://scholar.google.com/scholar?q=Small+Language+Models+Survey+Measurements+and+Insights+2409.15790) | [arXiv](https://arxiv.org/abs/2409.15790)
7. **A Survey of Small Language Models (2024)** - Nguyen, C. V., Shen, X., Aponte, R., Xia, Y., Basu, S., Nguyen, T. H., et al. *"A Survey of Small Language Models."* `arXiv:2410.20011`.  
   [Google Scholar](https://scholar.google.com/scholar?q=A+Survey+of+Small+Language+Models+2410.20011) | [arXiv](https://arxiv.org/abs/2410.20011)
8. **FineWeb & FineWeb-Edu (2024)** - Penedo, G., Kydlíček, H., Allal, L. B., Lozhkov, A., Mitchell, M., Raffel, C., von Werra, L., & Wolf, T. *"The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale."* `arXiv:2406.17557`.  
   [Google Scholar](https://scholar.google.com/scholar?q=The+FineWeb+Datasets+Decanting+the+Web+2406.17557) | [arXiv](https://arxiv.org/abs/2406.17557)
9. **DPO (NeurIPS 2023)** - Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. *"Direct Preference Optimization: Your Language Model is Secretly a Reward Model."* NeurIPS 2023 (`arXiv:2305.18290`).  
   [Google Scholar](https://scholar.google.com/scholar?q=Direct+Preference+Optimization+Your+Language+Model+is+Secretly+a+Reward+Model+2305.18290) | [arXiv](https://arxiv.org/abs/2305.18290)
10. **FlashAttention-2 (2023)** - Dao, T. *"FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning."* `arXiv:2307.08691`.  
    [Google Scholar](https://scholar.google.com/scholar?q=FlashAttention-2+Faster+Attention+with+Better+Parallelism+2307.08691) | [arXiv](https://arxiv.org/abs/2307.08691)
11. **QLoRA (2023)** - Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. *"QLoRA: Efficient Finetuning of Quantized LLMs."* `arXiv:2305.14314`.  
    [Google Scholar](https://scholar.google.com/scholar?q=QLoRA+Efficient+Finetuning+of+Quantized+LLMs+2305.14314) | [arXiv](https://arxiv.org/abs/2305.14314)
12. **AWQ (MLSys 2024)** - Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., & Han, S. *"AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration."* MLSys 2024 (`arXiv:2306.00978`).  
    [Google Scholar](https://scholar.google.com/scholar?q=AWQ+Activation-aware+Weight+Quantization+2306.00978) | [arXiv](https://arxiv.org/abs/2306.00978)
13. **BitNet b1.58 (2024)** - Ma, S., Wang, H., Ma, L., Wang, L., Wang, W., Huang, S., Dong, L., Wang, R., Xue, J., & Wei, F. *"The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits."* `arXiv:2402.17764`.  
    [Google Scholar](https://scholar.google.com/scholar?q=The+Era+of+1-bit+LLMs+2402.17764) | [arXiv](https://arxiv.org/abs/2402.17764)
14. **BitNet b1.58 2B4T (2025)** - Microsoft Research. *"BitNet b1.58 2B4T Technical Report."* `arXiv:2504.12285`.  
    [Google Scholar](https://scholar.google.com/scholar?q=BitNet+b1.58+2B4T+Technical+Report+2504.12285) | [arXiv](https://arxiv.org/abs/2504.12285)
