"""Shared optimizer, precision, and AMP utilities for pre-training, SFT, and DPO."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import torch

from slm.configuration import LanguageModelConfiguration
from slm.transformer import SmallLanguageModel

PRECISION_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def resolve_precision_context(
    model_precision: str,
    device: torch.device,
) -> tuple[torch.dtype, torch.amp.GradScaler, object]:
    """Return compute dtype, GradScaler, and autocast context for the active device."""
    if model_precision not in PRECISION_DTYPES:
        raise ValueError(f"Unsupported model_precision: {model_precision}")
    compute_dtype = PRECISION_DTYPES[model_precision] if device.type == "cuda" else torch.float32
    use_grad_scaler = device.type == "cuda" and compute_dtype == torch.float16
    gradient_scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
    autocast_context = (
        nullcontext()
        if device.type == "cpu"
        else torch.amp.autocast(device_type="cuda", dtype=compute_dtype)
    )
    return compute_dtype, gradient_scaler, autocast_context


def build_optimizer(
    model: SmallLanguageModel,
    optimizer_type: str,
    learning_rate: float,
    weight_decay: float,
    adam_beta1: float,
    adam_beta2: float,
) -> torch.optim.Optimizer:
    """Create AdamW or 8-bit AdamW with weight decay excluded from 1D normalization weights."""
    decayed_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and parameter.dim() >= 2
    ]
    non_decayed_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and parameter.dim() < 2
    ]
    parameter_groups = [
        {"params": decayed_parameters, "weight_decay": weight_decay},
        {"params": non_decayed_parameters, "weight_decay": 0.0},
    ]

    if optimizer_type == "adamw_8bit":
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit(
            parameter_groups,
            lr=learning_rate,
            betas=(adam_beta1, adam_beta2),
        )
    if optimizer_type == "adamw":
        return torch.optim.AdamW(
            parameter_groups,
            lr=learning_rate,
            betas=(adam_beta1, adam_beta2),
        )
    raise ValueError(f"Unsupported optimizer_type: {optimizer_type}")


def collate_masked_sequences(
    examples: list[tuple[torch.Tensor, torch.Tensor]],
    pad_token_id: int,
    max_sequence_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad variable-length (input_ids, target_ids) pairs to a 64-aligned length."""
    longest = max(len(inp) for inp, _ in examples)
    aligned_length = min(max_sequence_length, max(2, ((longest + 63) // 64) * 64))

    batch_inputs = torch.full((len(examples), aligned_length), pad_token_id, dtype=torch.long)
    batch_targets = torch.full((len(examples), aligned_length), -100, dtype=torch.long)
    for row_index, (inp, tgt) in enumerate(examples):
        seq_len = min(len(inp), aligned_length)
        batch_inputs[row_index, :seq_len] = inp[:seq_len].long()
        batch_targets[row_index, :seq_len] = tgt[:seq_len].long()

    if device.type == "cuda":
        return (
            batch_inputs.pin_memory().to(device, non_blocking=True),
            batch_targets.pin_memory().to(device, non_blocking=True),
        )
    return batch_inputs.to(device), batch_targets.to(device)


def save_training_checkpoint(
    path: Path,
    model: SmallLanguageModel,
    model_config: LanguageModelConfiguration,
    step: int,
    best_metric: float,
    metric_key: str = "best_validation_loss",
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: object | None = None,
) -> None:
    """Save weights-only or full resumable training checkpoint."""
    payload: dict[str, object] = {
        "step": step,
        metric_key: best_metric,
        "model_state_dict": model.state_dict(),
        "model_config": model_config.__dict__,
    }
    if optimizer is not None and scheduler is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
        payload["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(payload, path)
