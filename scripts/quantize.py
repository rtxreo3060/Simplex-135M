"""Quantize a trained Simplex-135M checkpoint to INT8 for fast local terminal inference."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from simplex.config import SimplexConfig
from simplex.model import SimplexForCausalLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply dynamic INT8 quantization to Simplex-135M.")
    parser.add_argument("--config", type=Path, default=Path("configs/model_135m.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to FP16/BF16/FP32 .pt file.")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/simplex-135m-int8.pt"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_cfg = SimplexConfig.from_yaml(args.config)
    model = SimplexForCausalLM(model_cfg).cpu().eval()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)

    quantized = torch.ao.quantization.quantize_dynamic(
        model, {nn.Linear}, dtype=torch.qint8
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(quantized, args.output)

    orig_mb = args.checkpoint.stat().st_size / (1024 * 1024)
    quant_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Saved INT8 quantized model to {args.output}")
    print(f"Size: {orig_mb:.1f} MB -> {quant_mb:.1f} MB")


if __name__ == "__main__":
    main()
