"""Pre-training loop for Simplex-135M tuned for a single NVIDIA RTX 3060 (12 GB VRAM)."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from simplex.config import PretrainConfig, SimplexConfig
from simplex.model import SimplexForCausalLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-train Simplex-135M from scratch.")
    parser.add_argument("--config", type=Path, default=Path("configs/pretrain_3060.yaml"))
    return parser.parse_args()


def get_cosine_lr(step: int, cfg: PretrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / max(1, cfg.warmup_steps)
    if step >= cfg.max_steps:
        return cfg.min_learning_rate
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_learning_rate + coeff * (cfg.learning_rate - cfg.min_learning_rate)


def sample_batch(
    shards: list[Path],
    batch_size: int,
    seq_len: int,
    device: torch.device,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    shard_path = shards[int(rng.integers(0, len(shards)))]
    tokens = np.memmap(shard_path, dtype=np.uint16, mode="r")
    if len(tokens) <= seq_len + 1:
        raise ValueError(f"Shard {shard_path} is shorter than seq_len + 1 ({seq_len + 1}).")

    starts = rng.integers(0, len(tokens) - seq_len - 1, size=batch_size)
    x = np.stack([tokens[s : s + seq_len].astype(np.int64) for s in starts])
    y = np.stack([tokens[s : s + seq_len].astype(np.int64) for s in starts])
    return (
        torch.from_numpy(x).to(device, non_blocking=True),
        torch.from_numpy(y).to(device, non_blocking=True),
    )


def main() -> None:
    args = parse_args()
    train_cfg = PretrainConfig.from_yaml(args.config)
    model_cfg = SimplexConfig.from_yaml(train_cfg.model_config)

    torch.manual_seed(train_cfg.seed)
    rng = np.random.default_rng(train_cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = getattr(torch, train_cfg.dtype)
    use_amp = device.type == "cuda"

    shards = sorted(Path(train_cfg.data_dir).glob("shard_*.bin"))
    if not shards:
        raise FileNotFoundError(
            f"No shard_*.bin files found in {train_cfg.data_dir}. Run scripts/prepare_data.py first."
        )

    model = SimplexForCausalLM(model_cfg).to(device)
    if train_cfg.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    if train_cfg.compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)

    print(f"Simplex-135M parameters: {model.count_parameters():,}")

    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": train_cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=train_cfg.learning_rate,
        betas=(train_cfg.beta1, train_cfg.beta2),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    out_dir = Path(train_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    for step in range(train_cfg.max_steps):
        t0 = time.perf_counter()
        lr = get_cosine_lr(step, train_cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0

        for _ in range(train_cfg.gradient_accumulation_steps):
            input_ids, labels = sample_batch(
                shards, train_cfg.micro_batch_size, train_cfg.seq_len, device, rng
            )
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(input_ids, labels=labels)
                loss = out["loss"] / train_cfg.gradient_accumulation_steps
            loss_accum += float(loss.detach())
            scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if step % train_cfg.log_interval == 0:
            dt = time.perf_counter() - t0
            tok_per_step = (
                train_cfg.micro_batch_size * train_cfg.gradient_accumulation_steps * train_cfg.seq_len
            )
            print(
                f"step {step:5d} | loss {loss_accum:.4f} | lr {lr:.2e} | "
                f"{tok_per_step / max(dt, 1e-6):,.0f} tok/s"
            )

        if (step + 1) % train_cfg.save_interval == 0 or (step + 1) == train_cfg.max_steps:
            ckpt = {
                "step": step + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "model_config": model_cfg.__dict__,
            }
            torch.save(ckpt, out_dir / "latest.pt")
            torch.save(ckpt, out_dir / f"step_{step + 1:06d}.pt")
            print(f"Saved checkpoint at step {step + 1} to {out_dir}")


if __name__ == "__main__":
    main()
