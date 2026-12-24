# Simplex-135M

Decoder-only language model written from scratch in PyTorch for single-GPU training and `bfloat16` CUDA inference on an RTX 3060 (12 GB VRAM). Built as a B.Tech CSE capstone project, starting with a `135M` baseline and scaling the same code and dataset mix up to `857M`.

- Setup, datasets, and build notes: [`docs/step_by_step_audit.md`](docs/step_by_step_audit.md)
- Release download & run guide: [`docs/run_release_guide.md`](docs/run_release_guide.md)
- Literature notes: [`docs/literature_review.md`](docs/literature_review.md)

## Try It Yourself (`Simplex-135m v.0.1.3`)

If you just want to download the trained weights (~258 MB) and chat with it locally, follow these steps (uses your NVIDIA GPU in `bfloat16` if you have one, or falls back to CPU):

```powershell
# 1. Clone the repo and create a virtual env
git clone https://github.com/rtxreo3060/Simplex-135M.git
cd Simplex-135M
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # on Linux/Mac: source .venv/bin/activate

# 2. Install just what's needed for inference (skip the CUDA index URL if you're on CPU/Mac)
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install tiktoken pyyaml

# 3. Grab the DPO checkpoint from the release page
curl.exe -L -o simplex-135m-dpo.pt https://github.com/rtxreo3060/Simplex-135M/releases/download/v1.0-135m/simplex-135m-dpo.pt

# 4. Run interactive chat
python scripts/generate_text.py --config configs/architecture_135m.yaml --checkpoint simplex-135m-dpo.pt --chat
```

You can also download `simplex-135m-dpo.pt` straight from the [latest release](https://github.com/rtxreo3060/Simplex-135M/releases/latest) in your browser and put it in the repo folder. Inside chat, type `reset` when switching to a new topic so older turns don't carry over, and `quit` to exit. (If you plan to run training or tests too, run `pip install -r requirements.txt` instead of step 2.) For macOS/Linux commands, single-prompt mode, flag reference, and troubleshooting, see [`docs/run_release_guide.md`](docs/run_release_guide.md).

## Architecture Configs

All configs share [`slm/transformer.py`](slm/transformer.py) (Pre-RMSNorm, RoPE, Grouped-Query Attention, SwiGLU, weight-tied embeddings, and chunked cross-entropy) with `tiktoken` (`gpt2`, padded to 50,304 tokens).

| Config | Params | Layers | Hidden | FFN | Heads (Q / KV) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| [`configs/architecture_135m.yaml`](configs/architecture_135m.yaml) | ~135.2M | 30 | 576 | 1536 | 9 / 3 |
| [`configs/architecture_760m.yaml`](configs/architecture_760m.yaml) | ~760.0M | 28 | 1536 | 4096 | 24 / 4 |
| [`configs/architecture_857m.yaml`](configs/architecture_857m.yaml) | ~857.5M | 32 | 1536 | 4096 | 24 / 4 |

## Training & Evaluation

```powershell
.\.venv\Scripts\Activate.ps1
pytest

# Tokenize a Hugging Face dataset into uint16 shards
python scripts/prepare_dataset.py --dataset HuggingFaceFW/fineweb-edu --subset sample-10BT --streaming --maximum-tokens 500000000

# Pre-training (pass --resume <ckpt>/latest_checkpoint.pt to continue an interrupted run)
python scripts/train_language_model.py --config configs/pretraining_135m_fineweb.yaml
python scripts/train_language_model.py --config configs/pretraining_135m_stage2_mix.yaml --init-from checkpoints/pretraining_135m_fineweb/best_model.pt
python scripts/train_language_model.py --config configs/pretraining_857m_rtx3060.yaml

# Post-training and evaluation
python scripts/train_sft.py --config configs/sft_135m_smoltalk.yaml
python scripts/train_dpo.py --config configs/dpo_135m_ultrafeedback.yaml
python scripts/evaluate_model.py --config configs/architecture_135m.yaml --checkpoint checkpoints/dpo_135m_ultrafeedback/best_model.pt
```

## 135M Numbers & Next Steps

- Stage 0 (`TinyStories`, 760 steps): `val_loss 1.7294`, perplexity `5.64`
- Stage 1 (`FineWeb-Edu`, 3,815 steps): `val_loss 3.6221`, perplexity `37.41`
- Stage 2 (6-dataset replay across ~1.06B token pool, 4,000 steps): macro `val_loss 2.7438`, macro perplexity `15.55` (`codeparrot-clean` PPL `4.60`)
- SFT (`SmolTalk` 100K, 3,125 steps): `val_loss 1.9184`, perplexity `6.81`
- DPO (`UltraFeedback` 60K, 1,863 steps): `best_val_loss 0.6604`, `60.7%` preference accuracy (~29 tok/s, ~534 MB VRAM)
- Next: train the `857M` config ([`configs/pretraining_857m_rtx3060.yaml`](configs/pretraining_857m_rtx3060.yaml), benchmarked at ~2,082 tok/s and 5.37 GB VRAM on RTX 3060), run SFT + DPO, and compare `135M` vs `857M`.

## References & License

See [`docs/literature_review.md`](docs/literature_review.md) for paper notes (SmolLM2, MobileLLM, MobileLLM-R1, TinyLlama, TinyStories, FineWeb, DPO, FlashAttention-2, QLoRA, AWQ).

Licensed under [Apache License 2.0](LICENSE).
