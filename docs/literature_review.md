# Literature Review: Small Language Models (135M to 857M)

- **Project:** `Simplex-135M` (B.Tech CSE Capstone: `135M` baseline and `857M` RTX 3060 model)
- **Hardware Target:** Single NVIDIA RTX 3060 (12 GB VRAM) for training and native `bfloat16` CUDA inference

---

## 1. Summary

Recent work on sub-billion language models (such as **SmolLM2-135M**, **MobileLLM-125M**, and **MobileLLM-R1-140M**) shows that smaller models can still produce fluent text and follow instructions when paired with three choices:

1. **Filtered educational data:** Curated datasets like *FineWeb-Edu*, *TinyStories*, *Cosmopedia*, and *FineMath* learn much faster per token than unfiltered web scrapes.
2. **Deep-and-thin decoder layout:** Narrower hidden sizes with more layers, **Grouped-Query Attention (GQA)**, **SwiGLU**, **RMSNorm**, **RoPE**, and tied input/output embeddings use a sub-billion parameter budget efficiently.
3. **Lightweight alignment:** **SFT** followed by **DPO** improves response quality without training a separate reward model or running PPO.

---

## 2. Summary Comparison Table of Key Literature

| Paper / System | Authors & Venue / Year | Parameter Scale | Key Methodology / Architecture | Primary Datasets | Relevance to `Simplex-135M` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SmolLM2** (*arXiv:2502.02737*) | Allal et al. (Hugging Face, 2025) | **135M**, 360M, 1.7B | Decoder-only Transformer + GQA; multi-stage data mixture; SFT + DPO post-training | **FineWeb-Edu**, DCLM, **FineMath**, **Stack-Edu**; **SmolTalk** (SFT); **UltraFeedback** (DPO) | Direct 135M reference architecture, open datasets, and SFT/DPO recipe |
| **MobileLLM** (*arXiv:2402.14905*) | Liu et al. (Meta, ICML 2024) | **125M**, 350M | **Deep-and-thin** architecture, embedding sharing, GQA, SwiGLU, block-wise weight sharing | Filtered web/pre-training corpora (evaluated up to 1T tokens) | Proves 125M accuracy gains (+2.7%) via deep-and-thin + tied embeddings |
| **MobileLLM-R1** (*arXiv:2509.24945*) | Zhao et al. (Meta AI, ICLR 2026) | **140M**, 360M, 950M | Deep-and-thin (140M: 15 layers, 9 Q-heads / 3 KV-heads, dim 576, MLP 2048); open reasoning recipe | ~2T curated high-quality tokens (4.2T total) for reasoning emergence | Exact 140M architectural blueprint & reasoning fine-tuning insights |
| **TinyLlama** (*arXiv:2401.02385*) | Zhang et al. (2024) | 1.1B | Llama-2 style (RoPE, RMSNorm, SwiGLU, GQA) + **FlashAttention-2** | **SlimPajama** + **Starcoderdata** (~7:3 NL-to-code ratio) | Open PyTorch pre-training stack & mixed NL/code data ratio |
| **TinyStories** (*arXiv:2305.07759*) | Eldan & Li (Microsoft, 2023) | 1M–33M | Small GPT/decoder-only models trained on synthetic child-level narratives | **TinyStories** (GPT-3.5/4 synthetic short stories) | Fast single-GPU sanity check & baseline validation under 12 GB VRAM |
| **FineWeb & FineWeb-Edu** (*arXiv:2406.17557*) | Penedo et al. (Hugging Face, 2024) | Dataset paper | Deduplication + heuristic/classifier quality filtering (Llama-3-70B-Instruct classifier) | **FineWeb** (15T tokens), **FineWeb-Edu** (1.3T tokens) | Primary high-signal pre-training corpus (accessible via 10BT sample) |
| **DPO** (*arXiv:2305.18290*) | Rafailov et al. (Stanford, NeurIPS 2023) | Method | Closed-form preference optimization via binary cross-entropy (no PPO / separate reward model) | Preference pairs (e.g., UltraFeedback) | Enables post-training alignment on a single 12 GB GPU |
| **FlashAttention-2** (*arXiv:2307.08691*) | Dao (2023) | System / Kernel | IO-aware exact attention with improved thread-block parallelism | N/A (Systems) | Reduces VRAM usage & speeds up PyTorch pre-training on RTX 3060 |
| **QLoRA** (*arXiv:2305.14314*) | Dettmers et al. (2023) | Method | 4-bit NormalFloat (NF4), double quantization, paged optimizers | Instruction datasets | Memory-bounded fine-tuning principles for single-GPU setups |
| **AWQ** (*arXiv:2306.00978*) | Lin et al. (MIT, MLSys 2024) | Compression | Activation-aware weight-only quantization preserving ~1% salient weight channels | Calibration subsets | Theory behind low-bit weight quantization with minimal perplexity loss |
| **BitNet b1.58** (*arXiv:2402.17764*, *2504.12285*) | Ma et al. (Microsoft, 2024–2025) | Compression / Arch | Ternary weights $\{-1, 0, 1\}$ trained from scratch (1.58 bits/weight) | Large-scale web/synthetic corpora | Future/ablation direction for ultra-fast CPU/terminal inference |
| **SLM Surveys** (*arXiv:2409.15790*, *arXiv:2410.20011*) | Lu et al. (2024); Nguyen et al. (2024) | 100M–5B (70+ models) | Taxonomy of SLM architectures, training recipes, pruning, quantization, and edge latency | Cross-model survey | Broad academic framing and taxonomy for capstone report |

---

## 3. Detailed Paper Summaries by Theme

### 3.1 Architecture & Pre-Training of ~125M–150M SLMs

#### 1. *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model*
* **Authors:** Loubna Ben Allal, Anton Lozhkov, Elie Bakouch, Gabriel Martín Blázquez, Guilherme Penedo, Lewis Tunstall, Leandro von Werra, Thomas Wolf, et al. (Hugging Face, 2025)
* **Identifier:** `arXiv:2502.02737`
* **Models:** `SmolLM2-135M` (135M params), `SmolLM2-360M`, `SmolLM2-1.7B`.
* **Methodology:** Uses a decoder-only Transformer with Grouped-Query Attention (GQA). Instead of scaling parameters, SmolLM2 demonstrates that multi-stage data-centric pre-training (progressively up-weighting math and code in later annealing stages) allows a 135M model to achieve strong language competence.
* **Datasets:**
  * **Pre-training:** *FineWeb-Edu*, *DCLM*, *FineMath* (curated mathematical reasoning), and *Stack-Edu* (filtered educational code).
  * **Post-training:** *SmolTalk* (custom multi-turn SFT corpus; 2 epochs, LR $3.0 \times 10^{-4}$) and *UltraFeedback* (DPO alignment; 2 epochs, LR $1.0 \times 10^{-6}$, $\beta = 0.5$).

#### 2. *MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases*
* **Authors:** Zechun Liu, Changsheng Zhao, Forrest N. Iandola, Chen Lai, Yuandong Tian, Vikas Chandra, et al. (Meta, ICML 2024)
* **Identifier:** `arXiv:2402.14905`
* **Models:** `MobileLLM-125M`, `MobileLLM-350M`, and `MobileLLM-LS` (layer-sharing).
* **Methodology:** Challenges wide-and-shallow Transformer defaults at the sub-billion scale. Demonstrates that a **deep-and-thin** layout paired with **embedding sharing** (tying token embedding and LM head weights), **SwiGLU**, and **GQA** delivers +2.7% zero-shot commonsense accuracy at 125M parameters compared to prior baselines.

#### 3. *MobileLLM-R1: Exploring the Limits of Sub-Billion Language Model Reasoners with Open Training Recipes*
* **Authors:** Changsheng Zhao, Ernie Chang, Zechun Liu, Chia-Jung Chang, Yuandong Tian, Vikas Chandra, et al. (Meta AI, ICLR 2026)
* **Identifier:** `arXiv:2509.24945`
* **Models:** `MobileLLM-R1-140M`, `MobileLLM-R1-360M`, `MobileLLM-R1-950M`.
* **Architecture Reference (`140M`):** 15 layers, hidden dimension 576, MLP intermediate size 2048, 9 query heads, 3 KV heads (GQA 3:1), tied embeddings.
* **Methodology:** Shows that step-by-step reasoning does not require >10T tokens; careful resampling and mid-training/post-training specialization enable strong reasoning emergence even below 1B parameters.

#### 4. *TinyLlama: An Open-Source Small Language Model*
* **Authors:** Peiyuan Zhang, Guangtao Zeng, Tianduo Wang, Wei Lu (2024)
* **Identifier:** `arXiv:2401.02385`
* **Methodology:** Adopts the Llama-2 architectural standard (**RoPE**, **RMSNorm**, **SwiGLU**, **GQA**) and integrates **FlashAttention-2** and FSDP for high-throughput PyTorch pre-training.
* **Datasets:** Combines natural language from **SlimPajama** with programming data from **Starcoderdata** in an approximate **7:3** ratio.

#### 5. *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*
* **Authors:** Ronen Eldan, Yuanzhi Li (Microsoft Research, 2023)
* **Identifier:** `arXiv:2305.07759`
* **Methodology & Dataset:** Introduces a synthetic dataset of short stories restricted to vocabulary understood by 3-to-4-year-olds. Proves that small models (<33M parameters) can generate grammatically coherent, consistent English rapidly—making *TinyStories* an ideal fast-iteration benchmark for validating a custom PyTorch training loop before scaling to *FineWeb-Edu*.

---

### 3.2 Surveys & Datasets

#### 6. *Small Language Models: Survey, Measurements, and Insights*
* **Authors:** Zhenyan Lu, Xiang Li, Dongqi Cai, Rongjie Yi, Fangming Liu, Xiwen Zhang, Nicholas D. Lane, Mengwei Xu (2024)
* **Identifier:** `arXiv:2409.15790`
* **Contribution:** Reviews 70+ open-source decoder-only SLMs (100M–5B parameters) across architectures, datasets, training algorithms, and empirical on-device memory/latency measurements.

#### 7. *A Survey of Small Language Models*
* **Authors:** Chien Van Nguyen, Xuan Shen, Ryan Aponte, Yu Xia, Samyadeep Basu, Thien Huu Nguyen, et al. (2024)
* **Identifier:** `arXiv:2410.20011`
* **Contribution:** Establishes a unified taxonomy covering SLM pre-training, distillation, pruning, and quantization under edge-hardware constraints.

#### 8. *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale*
* **Authors:** Guilherme Penedo, Hynek Kydlíček, Loubna Ben Allal, Anton Lozhkov, Margaret Mitchell, Colin Raffel, Leandro von Werra, Thomas Wolf (Hugging Face, 2024)
* **Identifier:** `arXiv:2406.17557`
* **Contribution:** Documents systematic Common Crawl cleaning and deduplication (15T tokens) and introduces **FineWeb-Edu** (1.3T tokens), filtered via an educational quality classifier trained on *Llama-3-70B-Instruct* annotations. Subsets such as `sample-10BT` are directly usable on single-GPU academic projects.

---

### 3.3 Post-Training, Single-GPU Optimization, and Quantization

#### 9. *Direct Preference Optimization (DPO): Your Language Model is Secretly a Reward Model*
* **Authors:** Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn (Stanford, NeurIPS 2023)
* **Identifier:** `arXiv:2305.18290`
* **Methodology:** Eliminates the need to train a separate reward model and run unstable PPO reinforcement learning. Optimizes the policy directly on `(prompt, chosen, rejected)` pairs using a closed-form binary cross-entropy objective, making alignment tractable on a single 12 GB GPU.

#### 10. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*
* **Authors:** Tri Dao (2023)
* **Identifier:** `arXiv:2307.08691`
* **Methodology:** IO-aware exact attention tiling that avoids materializing the quadratic $N \times N$ attention matrix in GPU HBM. Accessible directly in PyTorch via `torch.nn.functional.scaled_dot_product_attention` (SDPA), essential for keeping activations within 12 GB VRAM.

#### 11. *QLoRA: Efficient Finetuning of Quantized LLMs*
* **Authors:** Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer (2023)
* **Identifier:** `arXiv:2305.14314`
* **Methodology:** Introduces 4-bit NormalFloat (`NF4`), double quantization, and paged optimizers to minimize optimizer/weight memory during fine-tuning.

#### 12. *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*
* **Authors:** Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Song Han, et al. (MIT, MLSys 2024)
* **Identifier:** `arXiv:2306.00978`
* **Methodology:** Demonstrates that preserving ~1% of salient weight channels (selected via activation magnitudes rather than weight magnitudes) drastically reduces 4-bit weight quantization degradation without mixed-precision hardware overhead.

#### 13. *BitNet b1.58: The Era of 1-bit LLMs* & *BitNet b1.58 2B4T*
* **Authors:** Shuming Ma, Hongyu Wang, Furu Wei, et al. (Microsoft Research, 2024–2025)
* **Identifiers:** `arXiv:2402.17764`, `arXiv:2504.12285`
* **Methodology:** Constrains linear-layer weights to ternary values $\{-1, 0, 1\}$ (1.58 bits per weight), motivating ternary/low-bit quantization experiments for ultra-compact local inference.

---

## 4. Design Choices for This Project (RTX 3060 12 GB)

Applying these findings to a single 12 GB RTX 3060 gives the setup used in this repository:

1. **Two model sizes (`135M` baseline and `857M` target):**
   * The `135M` config uses 30 layers, hidden dim 576, SwiGLU MLP 1536, GQA (9 Q / 3 KV heads), RoPE, RMSNorm, and tied `50,304`-vocab embeddings. It trains fast (~9,500 tok/s) for testing data mixes, SFT, and DPO.
   * The `857M` config scales to 32 layers, hidden dim 1536, SwiGLU MLP 4096, and GQA (24 Q / 4 KV heads, head dim 64), fitting in 12 GB VRAM with `bfloat16`, `AdamW8bit`, chunked cross-entropy, and gradient checkpointing.
2. **Pre-training corpus (~1.064B tokens across 6 open datasets):**
   * Mixes *FineWeb-Edu* (`sample-10BT`, ~46.5%), *FinePDFs-Edu* (`eng_Latn`, ~14.0%), *Cosmopedia-v2* (~13.9%), *CodeParrot-Clean* (~9.3%, used because `Stack-Edu` and `Python-Edu` only publish `blob_id` metadata on Hugging Face), *TinyStories* (~9.3%), and *FineMath-4plus* (~7.0%).
   * Targets ~1.06B tokens (~8,100 steps at 131K tokens/step) for the initial `857M` run, using `bfloat16` AMP, SDPA, and gradient accumulation.
3. **Post-training within 12 GB VRAM:**
   * **SFT:** Full-parameter fine-tuning on 100K-200K *SmolTalk* dialogues with `-100` loss masking on non-assistant tokens.
   * **DPO:** Full-parameter alignment on *UltraFeedback* (~61K pairs) using precomputed or CPU-offloaded reference log-probabilities so `857M` fits without switching to LoRA.
4. **Native GPU inference and evaluation:**
   * Keep final inference in native `bfloat16` on CUDA (~258 MB at `135M`, ~1.7 GB at `857M`) rather than CPU quantization.
   * Compare `Base`, `SFT`, and `DPO` across per-domain perplexity, GPU `tok/s` and VRAM, optional `lm-evaluation-harness` benchmarks (`HellaSwag`, `PIQA`, `ARC-Easy`), and optional GPU `bitsandbytes` 4-bit/8-bit compression ablations.

---

## 5. References & Direct Links (Google Scholar and arXiv)

1. **SmolLM2 (2025)** — Allal, L. B., Lozhkov, A., Bakouch, E., Blázquez, G. M., Penedo, G., Tunstall, L., von Werra, L., Wolf, T., et al. *"SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model."* `arXiv:2502.02737`.  
   - [Google Scholar](https://scholar.google.com/scholar?q=SmolLM2+When+Smol+Goes+Big+2502.02737) | [arXiv](https://arxiv.org/abs/2502.02737)
2. **MobileLLM (ICML 2024)** — Liu, Z., Zhao, C., Iandola, F. N., Lai, C., Tian, Y., Fedorov, I., Xiong, Y., Chang, E., Shi, Y., Krishnamoorthi, R., Lai, L., & Chandra, V. *"MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases."* ICML 2024 (`arXiv:2402.14905`).  
   - [Google Scholar](https://scholar.google.com/scholar?q=MobileLLM+Optimizing+Sub-billion+Parameter+Language+Models+2402.14905) | [arXiv](https://arxiv.org/abs/2402.14905)
3. **MobileLLM-R1 (ICLR 2026)** — Zhao, C., Chang, E., Liu, Z., Chang, C.-J., Wen, W., Lai, C., Cao, S., Tian, Y., Krishnamoorthi, R., Shi, Y., & Chandra, V. *"MobileLLM-R1: Exploring the Limits of Sub-Billion Language Model Reasoners with Open Training Recipes."* ICLR 2026 (`arXiv:2509.24945`).  
   - [Google Scholar](https://scholar.google.com/scholar?q=MobileLLM-R1+Exploring+the+Limits+of+Sub-Billion+Language+Model+Reasoners+2509.24945) | [arXiv](https://arxiv.org/abs/2509.24945)
4. **TinyLlama (2024)** — Zhang, P., Zeng, G., Wang, T., & Lu, W. *"TinyLlama: An Open-Source Small Language Model."* `arXiv:2401.02385`.  
   - [Google Scholar](https://scholar.google.com/scholar?q=TinyLlama+An+Open-Source+Small+Language+Model+2401.02385) | [arXiv](https://arxiv.org/abs/2401.02385)
5. **TinyStories (2023)** — Eldan, R., & Li, Y. *"TinyStories: How Small Can Language Models Be and Still Speak Coherent English?"* `arXiv:2305.07759`.  
   - [Google Scholar](https://scholar.google.com/scholar?q=TinyStories+How+Small+Can+Language+Models+Be+2305.07759) | [arXiv](https://arxiv.org/abs/2305.07759)
6. **SLM Survey & Measurements (2024)** — Lu, Z., Li, X., Cai, D., Yi, R., Liu, F., Zhang, X., Lane, N. D., & Xu, M. *"Small Language Models: Survey, Measurements, and Insights."* `arXiv:2409.15790`.  
   - [Google Scholar](https://scholar.google.com/scholar?q=Small+Language+Models+Survey+Measurements+and+Insights+2409.15790) | [arXiv](https://arxiv.org/abs/2409.15790)
7. **A Survey of Small Language Models (2024)** — Nguyen, C. V., Shen, X., Aponte, R., Xia, Y., Basu, S., Nguyen, T. H., et al. *"A Survey of Small Language Models."* `arXiv:2410.20011`.  
   - [Google Scholar](https://scholar.google.com/scholar?q=A+Survey+of+Small+Language+Models+2410.20011) | [arXiv](https://arxiv.org/abs/2410.20011)
8. **FineWeb & FineWeb-Edu (2024)** — Penedo, G., Kydlíček, H., Allal, L. B., Lozhkov, A., Mitchell, M., Raffel, C., von Werra, L., & Wolf, T. *"The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale."* `arXiv:2406.17557`.  
   - [Google Scholar](https://scholar.google.com/scholar?q=The+FineWeb+Datasets+Decanting+the+Web+2406.17557) | [arXiv](https://arxiv.org/abs/2406.17557)
9. **DPO (NeurIPS 2023)** — Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. *"Direct Preference Optimization: Your Language Model is Secretly a Reward Model."* NeurIPS 2023 (`arXiv:2305.18290`).  
   - [Google Scholar](https://scholar.google.com/scholar?q=Direct+Preference+Optimization+Your+Language+Model+is+Secretly+a+Reward+Model+2305.18290) | [arXiv](https://arxiv.org/abs/2305.18290)
10. **FlashAttention-2 (2023)** — Dao, T. *"FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning."* `arXiv:2307.08691`.  
    - [Google Scholar](https://scholar.google.com/scholar?q=FlashAttention-2+Faster+Attention+with+Better+Parallelism+2307.08691) | [arXiv](https://arxiv.org/abs/2307.08691)
11. **QLoRA (2023)** — Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. *"QLoRA: Efficient Finetuning of Quantized LLMs."* `arXiv:2305.14314`.  
    - [Google Scholar](https://scholar.google.com/scholar?q=QLoRA+Efficient+Finetuning+of+Quantized+LLMs+2305.14314) | [arXiv](https://arxiv.org/abs/2305.14314)
12. **AWQ (MLSys 2024)** — Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., & Han, S. *"AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration."* MLSys 2024 (`arXiv:2306.00978`).  
    - [Google Scholar](https://scholar.google.com/scholar?q=AWQ+Activation-aware+Weight+Quantization+2306.00978) | [arXiv](https://arxiv.org/abs/2306.00978)
13. **BitNet b1.58 (2024)** — Ma, S., Wang, H., Ma, L., Wang, L., Wang, W., Huang, S., Dong, L., Wang, R., Xue, J., & Wei, F. *"The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits."* `arXiv:2402.17764`.  
    - [Google Scholar](https://scholar.google.com/scholar?q=The+Era+of+1-bit+LLMs+2402.17764) | [arXiv](https://arxiv.org/abs/2402.17764)
14. **BitNet b1.58 2B4T (2025)** — Microsoft Research. *"BitNet b1.58 2B4T Technical Report."* `arXiv:2504.12285`.  
    - [Google Scholar](https://scholar.google.com/scholar?q=BitNet+b1.58+2B4T+Technical+Report+2504.12285) | [arXiv](https://arxiv.org/abs/2504.12285)

