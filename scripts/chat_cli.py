"""Interactive local terminal chat CLI for Simplex-135M (FP16/BF16 or INT8 quantized)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from simplex.config import SimplexConfig
from simplex.model import SimplexForCausalLM
from simplex.tokenizer import load_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local terminal inference with Simplex-135M.")
    parser.add_argument("--config", type=Path, default=Path("configs/model_135m.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional model checkpoint path.")
    parser.add_argument("--quantized", action="store_true", help="Load full quantized model object on CPU.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    return parser.parse_args()


def load_model(args: argparse.Namespace, device: torch.device) -> SimplexForCausalLM:
    if args.quantized:
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required when --quantized is set.")
        return torch.load(args.checkpoint, map_location="cpu", weights_only=False).eval()

    model_cfg = SimplexConfig.from_yaml(args.config)
    model = SimplexForCausalLM(model_cfg).to(device).eval()
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
    else:
        print("Notice: No --checkpoint provided; running with untrained random weights.")
    return model


def main() -> None:
    args = parse_args()
    device = torch.device("cpu" if args.quantized or not torch.cuda.is_available() else "cuda")
    model = load_model(args, device)
    tokenizer = load_tokenizer()

    print(f"Simplex-135M ready on {device}. Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            prompt = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt.lower() in {"exit", "quit"}:
            break
        if not prompt:
            continue

        input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
        output_ids = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            eos_token_id=tokenizer.eos_token_id,
        )
        reply = tokenizer.decode(output_ids[0, input_ids.shape[1] :], skip_special_tokens=True)
        print(f"Simplex> {reply.strip()}\n")


if __name__ == "__main__":
    main()
