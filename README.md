# Simplex-135M

PyTorch implementation of a decoder-only Small Language Model (SLM) built from scratch for my B.Tech CSE capstone project, targeting single-GPU training and native `bfloat16` CUDA inference on an NVIDIA RTX 3060 (12 GB VRAM).

I am using the **135M** configuration as a fast baseline to test pre-training, evaluation, SFT, and DPO end-to-end before scaling the same codebase and dataset mix up to the **857M** model.

- Literature notes and paper links: [`docs/literature_review.md`](docs/literature_review.md)
- Environment setup, datasets, and build plan: [`docs/step_by_step_audit.md`](docs/step_by_step_audit.md)

## Model Configs

All model sizes share the same Transformer implementation in [`slm/transformer.py`](slm/transformer.py) (Pre-RMSNorm, RoPE, Grouped-Query Attention via `scaled_dot_product_attention`, SwiGLU, weight-tied embeddings, and chunked cross-entropy loss) with `tiktoken` (`gpt2`, padded to 50,304 tokens).

| Config | Params | Layers | Hidden | FFN | Heads (Q / KV) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| [`configs/architecture_135m.yaml`](configs/architecture_135m.yaml) | ~135.2M | 30 | 576 | 1536 | 9 / 3 | Baseline and post-training testbed |
| [`configs/architecture_760m.yaml`](configs/architecture_760m.yaml) | ~760.0M | 28 | 1536 | 4096 | 24 / 4 | Intermediate scaling config |
| [`configs/architecture_857m.yaml`](configs/architecture_857m.yaml) | ~857.5M | 32 | 1536 | 4096 | 24 / 4 | Main 12 GB RTX 3060 target |

## Try Simplex-135M (`v1.0-135m`)

Download the `v1.0-135m` weights (`~258 MB` each, `bfloat16`) from [GitHub Releases](https://github.com/rtxreo3060/Simplex-135M/releases/tag/v1.0-135m) and run locally (CUDA GPU in `bfloat16`, or CPU fallback):

- `simplex-135m-dpo.pt` — aligned chat model (recommended for `--chat`)
- `simplex-135m-sft.pt` — supervised fine-tuned chat model
- `simplex-135m-base.pt` — Stage 2 pre-trained base model (text completion)

```powershell
git clone https://github.com/rtxreo3060/Simplex-135M.git
cd Simplex-135M
pip install -r requirements.txt

# Download simplex-135m-dpo.pt from the v1.0-135m release page, then run:
python scripts/generate_text.py --config configs/architecture_135m.yaml --checkpoint simplex-135m-dpo.pt --chat
```

*(Note: `135M` is a small baseline trained on ~1.1B tokens, so it handles grammar, simple Python, and short Q&A well, while trivia/arithmetic accuracy improves once we scale to `857M`. Type `reset` between unrelated questions in `--chat` mode to clear conversation history.)*

## Setup and Commands

```powershell
.\.venv\Scripts\Activate.ps1
pytest
```

### Dataset preparation
Tokenizes Hugging Face datasets into memmapped `uint16` `.bin` shards under `data/pretraining/`:

```powershell
python scripts/prepare_dataset.py --dataset HuggingFaceFW/fineweb-edu --subset sample-10BT --streaming --maximum-tokens 500000000
```

### Pre-training
```powershell
# 135M TinyStories smoke test (760 steps)
python scripts/train_language_model.py --config configs/pretraining_tinystories_fast.yaml

# 135M FineWeb-Edu Stage 1 (3,815 steps)
python scripts/train_language_model.py --config configs/pretraining_135m_fineweb.yaml

# 135M Stage 2 continued pre-training across the 6-dataset mix
python scripts/train_language_model.py --config configs/pretraining_135m_stage2_mix.yaml --init-from checkpoints/pretraining_135m_fineweb/best_model.pt

# 857M pre-training on RTX 3060 (12 GB)
python scripts/train_language_model.py --config configs/pretraining_857m_rtx3060.yaml
```

Add `--resume <checkpoint>/latest_checkpoint.pt` to continue an interrupted run.

### Post-training and evaluation
```powershell
# SFT on SmolTalk (100K dialogues, 2 epochs)
python scripts/train_sft.py --config configs/sft_135m_smoltalk.yaml

# DPO on UltraFeedback (60K pairs, precomputed reference log-probs)
python scripts/train_dpo.py --config configs/dpo_135m_ultrafeedback.yaml

# Deterministic per-domain perplexity + GPU throughput eval
python scripts/evaluate_model.py --config configs/architecture_135m.yaml --checkpoint checkpoints/dpo_135m_ultrafeedback/best_model.pt
```

### Inference
Runs natively in `bfloat16` on CUDA using KV caching (supports `--chat` for multi-turn dialogue):

```powershell
python scripts/generate_text.py --config configs/architecture_135m.yaml --checkpoint checkpoints/dpo_135m_ultrafeedback/best_model.pt --chat
```

## Roadmap & Results

1. **135M Stage 0 (TinyStories):** 760 steps (`val_loss 1.7294`, perplexity `5.64`).
2. **135M Stage 1 (FineWeb-Edu, 500M tokens):** 3,815 steps (`val_loss 3.6221`, perplexity `37.41`).
3. **135M Stage 2 (Mixed Replay, ~1.06B token pool):** 4,000 steps across all 6 datasets (`macro val_loss 2.7438`, macro perplexity `15.55`; `codeparrot-clean` PPL `4.60`).
4. **135M Post-Training (SFT + DPO):**
   - SFT (`SmolTalk`, 3,125 steps): `val_loss 1.9184`, perplexity `6.81`.
   - DPO (`UltraFeedback`, 1,863 steps): `best_val_loss 0.6604`, `60.7%` preference accuracy (`~29 tok/s`, `~534 MB` VRAM).
5. **857M Scaling & Final Benchmarks:** Train [`configs/pretraining_857m_rtx3060.yaml`](configs/pretraining_857m_rtx3060.yaml) (`micro_batch_size: 2`, benchmarked at `5.37 GB` VRAM and `2,082 tok/s` on RTX 3060) for ~8,100 steps (~1.06B tokens, with 2B+ optional later), run the same SFT and DPO pipeline, and compare 135M vs 857M (`Base`, `SFT`, `DPO`, plus optional `bitsandbytes` 4-bit/8-bit GPU ablation and `lm-evaluation-harness` benchmarks).

## References

Paper summaries and links are in [`docs/literature_review.md`](docs/literature_review.md). Key references:

- **SmolLM2** (Allal et al., 2025) - [arXiv:2502.02737](https://arxiv.org/abs/2502.02737)
- **MobileLLM** (Liu et al., ICML 2024) - [arXiv:2402.14905](https://arxiv.org/abs/2402.14905)
- **MobileLLM-R1** (Zhao et al., ICLR 2026) - [arXiv:2509.24945](https://arxiv.org/abs/2509.24945)
- **TinyLlama** (Zhang et al., 2024) - [arXiv:2401.02385](https://arxiv.org/abs/2401.02385)
- **TinyStories** (Eldan & Li, 2023) - [arXiv:2305.07759](https://arxiv.org/abs/2305.07759)
- **FineWeb & FineWeb-Edu** (Penedo et al., 2024) - [arXiv:2406.17557](https://arxiv.org/abs/2406.17557)
- **DPO** (Rafailov et al., NeurIPS 2023) - [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
- **FlashAttention-2** (Dao, 2023) - [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
- **QLoRA** (Dettmers et al., 2023) - [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
- **AWQ** (Lin et al., MLSys 2024) - [arXiv:2306.00978](https://arxiv.org/abs/2306.00978)

## License

[Apache License 2.0](LICENSE)
