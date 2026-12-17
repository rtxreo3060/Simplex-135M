# Environment, Datasets, and Build Plan (`Simplex-135M`)

Notes on the local machine setup, Hugging Face datasets, and training plan for the **135M** baseline and **857M** RTX 3060 target.

- **Hardware:** Single NVIDIA GeForce RTX 3060 (12 GB VRAM) on Windows 11
- **Inference target:** Native `bfloat16` on CUDA (no CPU/laptop deployment target; optional `bitsandbytes` 4-bit/8-bit GPU comparison for benchmarking)
- **Tokenizer:** `tiktoken` (`gpt2`, padded to `50,304` vocab)
- **Timeline:** Capstone deadline December 2027

---

## 1. Local Environment

- **GPU:** `NVIDIA GeForce RTX 3060` (12,288 MiB VRAM, ~10.4 GB free at idle), driver `621.40`
- **Python & Tools:** `Python 3.12.10`, `uv 0.13.13`, `git`, `C:` drive (~240 GB free)
- **Core Packages (`.venv`):**
  - `torch==2.14.1+cu126` (`bfloat16`, `F.scaled_dot_product_attention`, gradient checkpointing)
  - `bitsandbytes==0.51.0` (`AdamW8bit` for fitting 857M training inside 12 GB VRAM, plus optional GPU 4-bit/8-bit evals)
  - `tiktoken==0.14.0`, `datasets==5.2.0`, `transformers==5.27.1`, `tokenizers==0.23.3`, `safetensors==0.8.0`
  - `numpy==2.5.5`, `pyyaml==6.0.5`, `tqdm==4.70.1`, `tensorboard==2.22.0`, `wandb==0.31.3`, `pytest==9.2.0`, `ruff==0.17.7`
- **Optional for later benchmarking:** `lm-evaluation-harness` (`lm_eval`) for `HellaSwag`, `PIQA`, and `ARC-Easy`.

---

## 2. Pre-Training Corpus (~1.064B Train + ~10.86M Val Tokens)

All 6 datasets sit in `data/pretraining/` as `uint16` binary shards (`train_*.bin`, `validation_*.bin`). `discover_shards_and_weights` in `scripts/train_language_model.py` samples from each folder proportionally to its token count.

| Subject | Dataset | Subset / Column | Train Tokens | Share | Notes |
| :--- | :--- | :--- | ---: | ---: | :--- |
| General web | [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | `sample-10BT` / `text` | `494,941,935` | `46.5%` | Educational web pages (used alone in Stage 1) |
| Books & papers | [`HuggingFaceFW/finepdfs-edu`](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu) | `eng_Latn` / `text` | `148,804,203` | `14.0%` | Longer-form PDFs, manuals, and articles |
| Textbooks | [`HuggingFaceTB/smollm-corpus`](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | `cosmopedia-v2` / `text` | `148,447,118` | `13.9%` | Synthetic textbook explanations and guides |
| Python code | [`codeparrot/codeparrot-clean`](https://huggingface.co/datasets/codeparrot/codeparrot-clean) | `default` / `content` | `98,876,852` | `9.3%` | Used instead of `smollm-corpus/python-edu` and `stack-edu`, which only provide Software Heritage `blob_id` metadata without raw code |
| Simple English | [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) | `default` / `text` | `98,981,720` | `9.3%` | Used for the Stage 0 smoke test and kept in replay |
| Math & logic | [`HuggingFaceTB/finemath`](https://huggingface.co/datasets/HuggingFaceTB/finemath) | `finemath-4plus` / `text` | `74,122,189` | `7.0%` | Step-by-step math and reasoning text |

For the 857M run, this ~1.06B-token pool is enough for an initial pass (~8,100 steps), and can be expanded to 2B+ tokens later if needed.

---

## 3. Post-Training Datasets

- **SFT:** [`HuggingFaceTB/smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) (`name="all"`, `split="train"`), capped to ~100K-200K dialogues with `-100` loss masking on non-assistant tokens. (`tatsu-lab/alpaca` works as a quick 52K single-turn sanity check.)
- **DPO:** [`HuggingFaceH4/ultrafeedback_binarized`](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) (`train_prefs` / `test_prefs`, ~61K preference pairs).

---

## 4. Build Plan

1. **Tokenizer & Shards:** Tokenize into `uint16` `.bin` shards with explicit `<|endoftext|>` boundaries (`scripts/prepare_dataset.py`).
2. **Model Architecture:** Decoder-only Transformer in [`slm/transformer.py`](../slm/transformer.py) supporting `135M`, `760M`, and `857M` configs, verified by [`tests/test_architecture.py`](../tests/test_architecture.py).
3. **Pre-Training:**
   - **135M Stage 0 (`TinyStories`):** 760 steps -> `val_loss 1.7294`, perplexity `5.64`.
   - **135M Stage 1 (`FineWeb-Edu`):** 3,815 steps -> `val_loss 3.6221`, perplexity `37.41`.
   - **135M Stage 2 (6-Dataset Replay):** 4,000 steps (`--init-from` Stage 1 `best_model.pt`, `configs/pretraining_135m_stage2_mix.yaml`, `~4.3 GB` VRAM, ~9,500 tok/s without gradient checkpointing) -> `macro val_loss 2.7438`, macro PPL `15.55` (`codeparrot-clean` PPL `4.60`).
   - **857M Flagship:** `configs/pretraining_857m_rtx3060.yaml` (`~8,100` steps, `micro_batch_size: 2`, `gradient_accumulation_steps: 64`, `use_gradient_checkpointing: true`, `AdamW8bit`, benchmarked at `5.37 GB` VRAM and `2,082 tok/s`).
4. **Full-Parameter SFT & DPO:**
   - `scripts/train_sft.py`: `100K` `SmolTalk` dialogues, 2 epochs (3,125 steps on 135M -> `val_loss 1.9184`, PPL `6.81`).
   - `scripts/train_dpo.py`: `60K` `UltraFeedback` pairs with precomputed reference log-probs so full-parameter 857M DPO also fits in 12 GB VRAM (1,863 steps on 135M -> `best_val_loss 0.6604`, `60.7%` preference accuracy).
5. **Evaluation & Comparison (`135M` vs `857M`):**
   - `scripts/evaluate_model.py`: deterministic per-domain validation perplexity, GPU `bfloat16` throughput (`tok/s`), peak VRAM, and checkpoint size across `Base`, `SFT`, and `DPO` (`135M` baseline results saved in `outputs/eval_135m_post_training.json`).
   - Next: run optional `lm-evaluation-harness` (`HellaSwag`, `PIQA`, `ARC-Easy`) and optional `bitsandbytes` 4-bit/8-bit GPU ablation benchmarks, then scale to `857M`.
   - `scripts/generate_text.py`: updated with `--chat` multi-turn formatting and `--repetition-penalty` for `bfloat16` CUDA chat.
