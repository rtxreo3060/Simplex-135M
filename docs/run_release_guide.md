# Step-by-Step Guide: Download and Run `Simplex-135m v.0.1.3`

This guide walks through downloading the latest release weights (`Simplex-135m v.0.1.3`, tag [`v1.0-135m`](https://github.com/rtxreo3060/Simplex-135M/releases/tag/v1.0-135m)) and running Simplex-135M locally for chat or text generation.

- **Release asset:** `simplex-135m-dpo.pt` (~258 MB / `270,476,129` bytes)
- **Model config:** [`configs/architecture_135m.yaml`](../configs/architecture_135m.yaml) (~135.2M parameters)
- **Runtime behavior:** Automatically uses CUDA in `bfloat16` if an NVIDIA GPU is available, or falls back to CPU in `float32`.

---

## Prerequisites

- **Git** installed and available in your terminal.
- **Python 3.10+** (tested on **Python 3.12.10**).
- **Internet access** on the first run (for downloading the weights, Python packages, and the `tiktoken` `gpt2` tokenizer files).
- **Optional:** An NVIDIA GPU with CUDA support for fast `bfloat16` inference (~534 MB VRAM peak on RTX 3060). Without a GPU, the script runs on CPU.

---

## Step 1: Clone the Repository

Open PowerShell (Windows) or a terminal (macOS/Linux) and clone the repo:

```bash
git clone https://github.com/rtxreo3060/Simplex-135M.git
cd Simplex-135M
```

---

## Step 2: Create and Activate a Virtual Environment

Create an isolated `.venv` folder inside the repository and activate it:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once and then re-run `.\.venv\Scripts\Activate.ps1`.

**Windows (Command Prompt):**
```cmd
python -m venv .venv
.\.venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

## Step 3: Install Inference Dependencies

Install PyTorch, `tiktoken`, and `pyyaml`:

**NVIDIA GPU (CUDA 12.6):**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install tiktoken pyyaml
```

**CPU / macOS (Apple Silicon or no NVIDIA GPU):**
```bash
pip install torch tiktoken pyyaml
```

> If you also plan to run training, evaluation, or the test suite, install the full dependency list with `pip install -r requirements.txt` instead (after installing the CUDA PyTorch wheel if you have an NVIDIA GPU).

---

## Step 4: Verify Your Environment (Optional)

Confirm that PyTorch installed properly and check whether CUDA is detected:

```bash
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
```

---

## Step 5: Download the `Simplex-135m v.0.1.3` Weights

Download `simplex-135m-dpo.pt` (~258 MB) into the root `Simplex-135M/` directory. (`*.pt` files are already listed in `.gitignore`, so the checkpoint will not clutter `git status`.)

**Option A — Windows PowerShell:**
```powershell
curl.exe -L -o simplex-135m-dpo.pt https://github.com/rtxreo3060/Simplex-135M/releases/download/v1.0-135m/simplex-135m-dpo.pt
```

**Option B — macOS / Linux:**
```bash
curl -L -o simplex-135m-dpo.pt https://github.com/rtxreo3060/Simplex-135M/releases/download/v1.0-135m/simplex-135m-dpo.pt
```

**Option C — Browser download:**
1. Open the [latest release page (`Simplex-135m v.0.1.3`)](https://github.com/rtxreo3060/Simplex-135M/releases/latest).
2. Under **Assets**, download `simplex-135m-dpo.pt`.
3. Move `simplex-135m-dpo.pt` into the root of your cloned `Simplex-135M` folder (next to `README.md`).

Verify the file is present and has the expected size (~270,476,129 bytes / ~258 MB):

```powershell
# Windows PowerShell
Get-Item simplex-135m-dpo.pt | Select-Object Name, Length
```

```bash
# macOS / Linux
ls -lh simplex-135m-dpo.pt
```

---

## Step 6: Run Simplex-135M

### A. Interactive Multi-Turn Chat (Recommended)

Start a multi-turn chat session using the DPO checkpoint:

```bash
python scripts/generate_text.py --config configs/architecture_135m.yaml --checkpoint simplex-135m-dpo.pt --chat
```

When ready, you will see:

```text
Chat ready (135,178,560 params on cuda). Type 'reset' to clear history or 'quit' to exit.

User>
```

*(It will print `on cpu` instead of `on cuda` if running without a CUDA GPU.)*

Built-in chat commands:
- Type your message and press **Enter** to get a reply.
- Type `reset` to clear conversation history before switching to a new topic.
- Type `quit` or `exit` (or press `Ctrl+C`) to leave chat.

### B. Single Chat Prompt (One-Shot)

Get a single chat-formatted response and exit:

```bash
python scripts/generate_text.py --config configs/architecture_135m.yaml --checkpoint simplex-135m-dpo.pt --chat --prompt "Explain recursion in two sentences."
```

### C. Raw Text Completion Mode

Omit `--chat` to prompt the model directly without `<|user|>` / `<|assistant|>` chat formatting:

```bash
# Interactive completion loop
python scripts/generate_text.py --config configs/architecture_135m.yaml --checkpoint simplex-135m-dpo.pt

# Single completion prompt
python scripts/generate_text.py --config configs/architecture_135m.yaml --checkpoint simplex-135m-dpo.pt --prompt "def fibonacci(n):"
```

---

## Optional Generation Flags

All flags supported by [`scripts/generate_text.py`](../scripts/generate_text.py):

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--config` | `configs/architecture_760m.yaml` | Path to architecture YAML (**always pass `configs/architecture_135m.yaml` for this release**) |
| `--checkpoint` | `None` | Path to the downloaded `.pt` file (omit only for untrained sanity checks) |
| `--encoding` | `gpt2` | `tiktoken` tokenizer encoding name |
| `--chat` | `False` | Enable `<|user|>` / `<|assistant|>` multi-turn chat formatting |
| `--system-prompt` | `"You are Simplex, a helpful and concise AI assistant."` | System instruction prepended in `--chat` mode |
| `--prompt` | `None` | Run a single prompt and exit instead of starting an interactive loop |
| `--maximum-new-tokens` | `256` | Maximum number of tokens to generate per reply |
| `--temperature` | `0.7` | Sampling temperature (lower = more deterministic, higher = more varied) |
| `--top-k` | `40` | Top-k sampling cutoff |
| `--repetition-penalty` | `1.05` | Penalizes repeating already-generated tokens |

Example with custom sampling settings:

```bash
python scripts/generate_text.py --config configs/architecture_135m.yaml --checkpoint simplex-135m-dpo.pt --chat --temperature 0.5 --top-k 30 --maximum-new-tokens 160
```

---

## Troubleshooting

- **Shape mismatch / `RuntimeError` while loading checkpoint:** Make sure you passed `--config configs/architecture_135m.yaml`. The script defaults to `configs/architecture_760m.yaml` if `--config` is omitted.
- **`FileNotFoundError: simplex-135m-dpo.pt`:** Run the command from inside the `Simplex-135M/` directory, or pass the full path to `--checkpoint`.
- **PowerShell `Activate.ps1 cannot be loaded`:** Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` and activate `.venv` again.
- **Slow responses on CPU:** Generation runs in `float32` on CPU and is noticeably slower than CUDA `bfloat16`. Pass a smaller `--maximum-new-tokens` (e.g., `--maximum-new-tokens 96`) for faster replies.
- **`CUDA available: False` even with an NVIDIA GPU:** Reinstall the CUDA wheel inside your active virtual environment (`pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126`) and ensure your NVIDIA driver is up to date.
- **Model mixes up topics in chat:** Type `reset` in `--chat` mode to clear previous turns from the conversation history.
- **Note on model size:** `Simplex-135M` is a compact ~135M-parameter baseline model. It handles general phrasing, simple Python, and short Q&A well, though factual/arithmetic accuracy is limited compared to larger models.
