"""Scalable single-GPU pre-training loop supporting 135M to 857M+ parameters on 12 GB VRAM."""

from __future__ import annotations

import argparse
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from slm.configuration import LanguageModelConfiguration, PretrainingConfiguration
from slm.transformer import SmallLanguageModel


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-train a scalable Small Language Model.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/pretraining_rtx3060.yaml"),
        help="Path to pre-training YAML configuration.",
    )
    checkpoint_group = parser.add_mutually_exclusive_group()
    checkpoint_group.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional checkpoint file to resume training (restores weights, optimizer, scheduler, and step).",
    )
    checkpoint_group.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Optional checkpoint file to initialize model weights only for continued pre-training.",
    )
    return parser.parse_args()


def discover_shards_and_weights(
    dataset_directory: Path,
    file_pattern: str,
    storage_dtype: np.dtype,
    sequence_length: int,
) -> tuple[list[Path], np.ndarray, int]:
    """Recursively find binary shards and weight them proportionally by token count."""
    bytes_per_token = np.dtype(storage_dtype).itemsize
    valid_paths: list[Path] = []
    available_windows: list[int] = []
    total_tokens = 0

    for shard_path in sorted(dataset_directory.rglob(file_pattern)):
        token_count = shard_path.stat().st_size // bytes_per_token
        window_count = token_count - sequence_length - 1
        if window_count > 0:
            valid_paths.append(shard_path)
            available_windows.append(window_count)
            total_tokens += token_count

    if not valid_paths:
        return [], np.array([], dtype=np.float64), 0

    weights = np.array(available_windows, dtype=np.float64)
    weights /= weights.sum()
    return valid_paths, weights, total_tokens


def sample_token_batch(
    shard_paths: list[Path],
    shard_weights: np.ndarray,
    batch_size: int,
    sequence_length: int,
    device: torch.device,
    random_generator: np.random.Generator,
    storage_dtype: np.dtype,
) -> torch.Tensor:
    """Sample random contiguous token sequences proportionally across multiple dataset shards."""
    selected_index = int(random_generator.choice(len(shard_paths), p=shard_weights))
    selected_shard = shard_paths[selected_index]
    token_memmap = np.memmap(selected_shard, dtype=storage_dtype, mode="r")
    maximum_start_index = len(token_memmap) - sequence_length - 1

    start_indices = random_generator.integers(0, maximum_start_index, size=batch_size)
    batch_array = np.stack(
        [token_memmap[index : index + sequence_length].astype(np.int64) for index in start_indices]
    )
    batch_tensor = torch.from_numpy(batch_array)
    if device.type == "cuda":
        return batch_tensor.pin_memory().to(device, non_blocking=True)
    return batch_tensor.to(device)


@torch.inference_mode()
def evaluate_validation_loss(
    model: SmallLanguageModel,
    validation_shards: list[Path],
    validation_weights: np.ndarray,
    training_config: PretrainingConfiguration,
    device: torch.device,
    autocast_context: object,
    random_generator: np.random.Generator,
    storage_dtype: np.dtype,
) -> float:
    """Compute average cross-entropy loss across held-out validation batches."""
    model.eval()
    losses: list[float] = []
    for _ in range(training_config.evaluation_batches):
        token_batch = sample_token_batch(
            validation_shards,
            validation_weights,
            training_config.micro_batch_size,
            training_config.sequence_length,
            device,
            random_generator,
            storage_dtype,
        )
        with autocast_context:
            outputs = model(token_batch, target_token_ids=token_batch)
        losses.append(float(outputs["loss"].item()))
    model.train()
    return sum(losses) / max(1, len(losses))


def build_optimizer(
    model: SmallLanguageModel,
    training_config: PretrainingConfiguration,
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
        {"params": decayed_parameters, "weight_decay": training_config.weight_decay},
        {"params": non_decayed_parameters, "weight_decay": 0.0},
    ]

    if training_config.optimizer_type == "adamw_8bit":
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit(
            parameter_groups,
            lr=training_config.learning_rate,
            betas=(training_config.adam_beta1, training_config.adam_beta2),
        )
    if training_config.optimizer_type == "adamw":
        return torch.optim.AdamW(
            parameter_groups,
            lr=training_config.learning_rate,
            betas=(training_config.adam_beta1, training_config.adam_beta2),
        )
    raise ValueError(f"Unsupported optimizer_type: {training_config.optimizer_type}")


def main() -> None:
    arguments = parse_arguments()
    training_config = PretrainingConfiguration.from_yaml(arguments.config)
    model_config = LanguageModelConfiguration.from_yaml(training_config.architecture_config_path)

    torch.manual_seed(training_config.random_seed)
    random_generator = np.random.default_rng(training_config.random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    storage_dtype = np.uint16 if model_config.vocabulary_size <= 65535 else np.uint32

    dataset_dir = Path(training_config.dataset_directory)
    training_shards, training_weights, total_train_tokens = discover_shards_and_weights(
        dataset_dir, "train_*.bin", storage_dtype, training_config.sequence_length
    )
    validation_shards, validation_weights, total_val_tokens = discover_shards_and_weights(
        dataset_dir, "validation_*.bin", storage_dtype, training_config.sequence_length
    )
    if not training_shards:
        raise FileNotFoundError(
            f"No usable train_*.bin shards found in {dataset_dir}. "
            "Run scripts/prepare_dataset.py first."
        )
    print(
        f"Discovered {total_train_tokens:,} training tokens across {len(training_shards)} shard(s) "
        f"and {total_val_tokens:,} validation tokens across {len(validation_shards)} shard(s)."
    )

    precision_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    compute_dtype = precision_map[training_config.model_precision]
    model = SmallLanguageModel(model_config).to(device=device, dtype=compute_dtype)
    if training_config.use_gradient_checkpointing:
        model.enable_gradient_checkpointing()

    print(
        f"Initialized SmallLanguageModel with {model.count_parameters():,} parameters "
        f"({training_config.model_precision}, optimizer={training_config.optimizer_type})."
    )

    optimizer = build_optimizer(model, training_config)
    warmup_scheduler = LinearLR(
        optimizer, start_factor=0.05, total_iters=max(1, training_config.warmup_steps)
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(1, training_config.maximum_steps - training_config.warmup_steps),
        eta_min=training_config.minimum_learning_rate,
    )
    learning_rate_scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[training_config.warmup_steps],
    )

    use_grad_scaler = device.type == "cuda" and compute_dtype == torch.float16
    gradient_scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
    autocast_context = (
        nullcontext()
        if device.type == "cpu"
        else torch.amp.autocast(device_type="cuda", dtype=compute_dtype)
    )

    checkpoint_dir = Path(training_config.checkpoint_directory)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    starting_step = 0
    best_validation_loss = float("inf")
    if arguments.resume is not None:
        checkpoint_data = torch.load(arguments.resume, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint_data["model_state_dict"])
        optimizer.load_state_dict(checkpoint_data["optimizer_state_dict"])
        learning_rate_scheduler.load_state_dict(checkpoint_data["scheduler_state_dict"])
        starting_step = int(checkpoint_data["step"])
        best_validation_loss = float(checkpoint_data.get("best_validation_loss", float("inf")))
        print(f"Resumed training from {arguments.resume} at step {starting_step}.")
    elif arguments.init_from is not None:
        checkpoint_data = torch.load(arguments.init_from, map_location=device, weights_only=True)
        state_dict = checkpoint_data.get("model_state_dict", checkpoint_data)
        model.load_state_dict(state_dict)
        print(f"Initialized model weights from {arguments.init_from} (fresh Stage 2 schedule at step 0).")

    tensorboard_writer = None
    if training_config.use_tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        tensorboard_writer = SummaryWriter(log_dir=str(checkpoint_dir / "tensorboard"))

    wandb_run = None
    if training_config.use_wandb:
        import wandb

        wandb_run = wandb.init(
            project=training_config.wandb_project_name,
            config={**model_config.__dict__, **training_config.__dict__},
        )

    tokens_per_optimizer_step = (
        training_config.micro_batch_size
        * training_config.gradient_accumulation_steps
        * training_config.sequence_length
    )

    model.train()
    for step in range(starting_step, training_config.maximum_steps):
        step_start_time = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0

        for _ in range(training_config.gradient_accumulation_steps):
            token_batch = sample_token_batch(
                training_shards,
                training_weights,
                training_config.micro_batch_size,
                training_config.sequence_length,
                device,
                random_generator,
                storage_dtype,
            )
            with autocast_context:
                outputs = model(token_batch, target_token_ids=token_batch)
                scaled_loss = outputs["loss"] / training_config.gradient_accumulation_steps

            accumulated_loss += float(scaled_loss.detach())
            gradient_scaler.scale(scaled_loss).backward()

        # Unscale gradients before clipping, then step the scheduler once per optimizer update.
        gradient_scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), training_config.gradient_clip_norm)
        gradient_scaler.step(optimizer)
        gradient_scaler.update()
        learning_rate_scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        if step % training_config.logging_interval == 0:
            elapsed_seconds = max(time.perf_counter() - step_start_time, 1e-6)
            tokens_per_second = tokens_per_optimizer_step / elapsed_seconds
            print(
                f"step {step:6d}/{training_config.maximum_steps} | "
                f"train_loss {accumulated_loss:.4f} | lr {current_lr:.2e} | "
                f"{tokens_per_second:,.0f} tok/s"
            )
            if tensorboard_writer is not None:
                tensorboard_writer.add_scalar("train/loss", accumulated_loss, step)
                tensorboard_writer.add_scalar("train/learning_rate", current_lr, step)
            if wandb_run is not None:
                wandb_run.log({"train/loss": accumulated_loss, "train/lr": current_lr}, step=step)

        if (
            validation_shards
            and step > 0
            and step % training_config.evaluation_interval == 0
        ):
            validation_loss = evaluate_validation_loss(
                model,
                validation_shards,
                validation_weights,
                training_config,
                device,
                autocast_context,
                random_generator,
                storage_dtype,
            )
            validation_perplexity = math.exp(min(validation_loss, 20.0))
            print(
                f"eval step {step:6d} | val_loss {validation_loss:.4f} | "
                f"perplexity {validation_perplexity:.2f}"
            )
            if tensorboard_writer is not None:
                tensorboard_writer.add_scalar("validation/loss", validation_loss, step)
                tensorboard_writer.add_scalar("validation/perplexity", validation_perplexity, step)
            if wandb_run is not None:
                wandb_run.log(
                    {"val/loss": validation_loss, "val/perplexity": validation_perplexity},
                    step=step,
                )

            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                torch.save(
                    {
                        "step": step + 1,
                        "best_validation_loss": best_validation_loss,
                        "model_state_dict": model.state_dict(),
                        "model_config": model_config.__dict__,
                    },
                    checkpoint_dir / "best_model.pt",
                )

        if (step + 1) % training_config.checkpoint_interval == 0 or (
            step + 1
        ) == training_config.maximum_steps:
            checkpoint_payload = {
                "step": step + 1,
                "best_validation_loss": best_validation_loss,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": learning_rate_scheduler.state_dict(),
                "model_config": model_config.__dict__,
            }
            torch.save(checkpoint_payload, checkpoint_dir / "latest_checkpoint.pt")
            print(f"Saved resumable checkpoint at step {step + 1} to {checkpoint_dir}.")

    if tensorboard_writer is not None:
        tensorboard_writer.close()
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
