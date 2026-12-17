"""Supervised Fine-Tuning (SFT) on multi-turn chat dialogues with -100 prompt masking."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import tiktoken
import torch
from datasets import load_dataset
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from slm.chat import encode_chat_conversation
from slm.configuration import LanguageModelConfiguration, SftConfiguration
from slm.training import build_optimizer, resolve_precision_context
from slm.transformer import SmallLanguageModel


class PackedChatDataset:
    """Memory-compact variable-length chat dataset backed by flat 1D tensors."""

    def __init__(
        self,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor,
        offsets: torch.Tensor,
    ) -> None:
        self.input_ids = input_ids
        self.target_ids = target_ids
        self.offsets = offsets
        self.lengths = (offsets[1:] - offsets[:-1]).tolist()

    def __len__(self) -> int:
        return len(self.lengths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = int(self.offsets[index])
        end = int(self.offsets[index + 1])
        return self.input_ids[start:end], self.target_ids[start:end]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Supervised Fine-Tuning (SFT) for SmallLanguageModel.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/sft_135m_smoltalk.yaml"),
        help="Path to SFT YAML configuration.",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Optional override for base checkpoint path.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional SFT checkpoint to resume training from.",
    )
    return parser.parse_args()


def build_or_load_sft_split(
    dataset_name: str,
    dataset_subset: str | None,
    split: str,
    max_examples: int,
    max_sequence_length: int,
    tokenizer: tiktoken.Encoding,
    cache_directory: Path,
) -> PackedChatDataset:
    """Stream, chat-encode, and cache an SFT dataset split as packed flat tensors."""
    cache_directory.mkdir(parents=True, exist_ok=True)
    safe_name = dataset_name.split("/")[-1].replace(" ", "_")
    subset_tag = f"__{dataset_subset}" if dataset_subset else ""
    cache_path = (
        cache_directory
        / f"{safe_name}{subset_tag}_{split}_{max_examples}_seq{max_sequence_length}_{tokenizer.name}.pt"
    )
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        dataset = PackedChatDataset(
            payload["input_ids"], payload["target_ids"], payload["offsets"]
        )
        print(f"Loaded cached SFT {split} split ({len(dataset):,} examples) from {cache_path}.")
        return dataset

    stream = load_dataset(dataset_name, name=dataset_subset, split=split, streaming=True)
    flat_inputs: list[int] = []
    flat_targets: list[int] = []
    offsets: list[int] = [0]
    kept = 0

    for row in tqdm(stream, desc=f"Preparing SFT {split} ({dataset_name})"):
        messages = row.get("messages")
        if not messages:
            continue
        encoded = encode_chat_conversation(messages, tokenizer, max_sequence_length)
        if encoded is None:
            continue
        example_inputs, example_targets = encoded
        flat_inputs.extend(example_inputs)
        flat_targets.extend(example_targets)
        offsets.append(len(flat_inputs))
        kept += 1
        if kept >= max_examples:
            break

    if kept == 0:
        raise RuntimeError(f"No valid SFT examples extracted from {dataset_name} ({split}).")

    input_tensor = torch.tensor(flat_inputs, dtype=torch.int32)
    target_tensor = torch.tensor(flat_targets, dtype=torch.int32)
    offset_tensor = torch.tensor(offsets, dtype=torch.int64)
    torch.save(
        {"input_ids": input_tensor, "target_ids": target_tensor, "offsets": offset_tensor},
        cache_path,
    )
    print(f"Cached {kept:,} SFT {split} examples to {cache_path}.")
    return PackedChatDataset(input_tensor, target_tensor, offset_tensor)


def collate_sft_batch(
    dataset: PackedChatDataset,
    indices: list[int],
    pad_token_id: int,
    max_sequence_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad a batch to a 64-aligned length with -100 on padded target positions."""
    examples = [dataset[idx] for idx in indices]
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


def build_epoch_microbatches(
    dataset: PackedChatDataset,
    micro_batch_size: int,
    random_generator: np.random.Generator,
) -> list[list[int]]:
    """Shuffle examples, group into length-sorted pools to reduce padding, and shuffle microbatches."""
    shuffled = random_generator.permutation(len(dataset)).tolist()
    pool_size = micro_batch_size * 32
    microbatches: list[list[int]] = []

    for pool_start in range(0, len(shuffled), pool_size):
        pool = shuffled[pool_start : pool_start + pool_size]
        pool.sort(key=lambda idx: dataset.lengths[idx])
        for batch_start in range(0, len(pool), micro_batch_size):
            batch = pool[batch_start : batch_start + micro_batch_size]
            if len(batch) == micro_batch_size:
                microbatches.append(batch)

    order = random_generator.permutation(len(microbatches))
    return [microbatches[i] for i in order]


@torch.inference_mode()
def evaluate_sft_loss(
    model: SmallLanguageModel,
    eval_dataset: PackedChatDataset,
    batch_size: int,
    pad_token_id: int,
    max_sequence_length: int,
    device: torch.device,
    autocast_context: object,
) -> float:
    """Deterministically evaluate SFT cross-entropy over the held-out chat split."""
    model.eval()
    total_weighted_loss = 0.0
    total_supervised_tokens = 0

    for start in range(0, len(eval_dataset), batch_size):
        indices = list(range(start, min(start + batch_size, len(eval_dataset))))
        batch_inputs, batch_targets = collate_sft_batch(
            eval_dataset, indices, pad_token_id, max_sequence_length, device
        )
        valid_tokens = int((batch_targets[:, 1:] != -100).sum().item())
        if valid_tokens == 0:
            continue
        with autocast_context:
            outputs = model(batch_inputs, target_token_ids=batch_targets)
        total_weighted_loss += float(outputs["loss"].item()) * valid_tokens
        total_supervised_tokens += valid_tokens

    model.train()
    return total_weighted_loss / max(1, total_supervised_tokens)


def save_sft_checkpoint(
    path: Path,
    model: SmallLanguageModel,
    model_config: LanguageModelConfiguration,
    step: int,
    best_validation_loss: float,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: object | None = None,
) -> None:
    payload: dict[str, object] = {
        "step": step,
        "best_validation_loss": best_validation_loss,
        "model_state_dict": model.state_dict(),
        "model_config": model_config.__dict__,
    }
    if optimizer is not None and scheduler is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
        payload["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(payload, path)


def main() -> None:
    arguments = parse_arguments()
    sft_config = SftConfiguration.from_yaml(arguments.config)
    model_config = LanguageModelConfiguration.from_yaml(sft_config.architecture_config_path)

    torch.manual_seed(sft_config.random_seed)
    random_generator = np.random.default_rng(sft_config.random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = tiktoken.get_encoding(sft_config.encoding)

    cache_dir = Path(sft_config.cache_directory)
    train_dataset = build_or_load_sft_split(
        sft_config.dataset_name,
        sft_config.dataset_subset,
        "train",
        sft_config.max_train_examples,
        sft_config.maximum_sequence_length,
        tokenizer,
        cache_dir,
    )
    eval_dataset = build_or_load_sft_split(
        sft_config.dataset_name,
        sft_config.dataset_subset,
        "test",
        sft_config.max_eval_examples,
        sft_config.maximum_sequence_length,
        tokenizer,
        cache_dir,
    )

    compute_dtype, gradient_scaler, autocast_context = resolve_precision_context(
        sft_config.model_precision, device
    )
    model = SmallLanguageModel(model_config).to(device=device, dtype=compute_dtype)
    if sft_config.use_gradient_checkpointing:
        model.enable_gradient_checkpointing()

    optimizer = build_optimizer(
        model,
        sft_config.optimizer_type,
        sft_config.learning_rate,
        sft_config.weight_decay,
        sft_config.adam_beta1,
        sft_config.adam_beta2,
    )

    epoch_batches_list = [
        build_epoch_microbatches(train_dataset, sft_config.micro_batch_size, random_generator)
        for _ in range(sft_config.epochs)
    ]
    all_microbatches = [batch for epoch_batches in epoch_batches_list for batch in epoch_batches]
    total_optimizer_steps = len(all_microbatches) // sft_config.gradient_accumulation_steps
    if total_optimizer_steps == 0:
        raise ValueError("Not enough training microbatches for one optimizer step.")

    warmup_steps = max(1, int(total_optimizer_steps * sft_config.warmup_ratio))
    warmup_scheduler = LinearLR(optimizer, start_factor=0.05, total_iters=warmup_steps)
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(1, total_optimizer_steps - warmup_steps),
        eta_min=sft_config.minimum_learning_rate,
    )
    scheduler = SequentialLR(
        optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_steps]
    )

    checkpoint_dir = Path(sft_config.checkpoint_directory)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    starting_step = 0
    best_validation_loss = float("inf")

    if arguments.resume is not None:
        ckpt = torch.load(arguments.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        starting_step = int(ckpt["step"])
        best_validation_loss = float(ckpt.get("best_validation_loss", float("inf")))
        print(f"Resumed SFT from {arguments.resume} at step {starting_step}/{total_optimizer_steps}.")
    else:
        init_path = arguments.init_from or Path(sft_config.init_checkpoint_path)
        ckpt = torch.load(init_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        print(
            f"Initialized SFT weights from {init_path} "
            f"({len(train_dataset):,} train / {len(eval_dataset):,} eval examples, "
            f"{total_optimizer_steps:,} optimizer steps)."
        )

    tensorboard_writer = None
    if sft_config.use_tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        tensorboard_writer = SummaryWriter(log_dir=str(checkpoint_dir / "tensorboard"))

    model.train()
    grad_accum = sft_config.gradient_accumulation_steps

    for step in range(starting_step, total_optimizer_steps):
        step_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        step_tokens = 0

        batch_offset = step * grad_accum
        for micro_index in range(grad_accum):
            indices = all_microbatches[batch_offset + micro_index]
            batch_inputs, batch_targets = collate_sft_batch(
                train_dataset,
                indices,
                tokenizer.eot_token,
                sft_config.maximum_sequence_length,
                device,
            )
            step_tokens += int(batch_inputs.numel())
            with autocast_context:
                outputs = model(batch_inputs, target_token_ids=batch_targets)
                scaled_loss = outputs["loss"] / grad_accum
            accumulated_loss += float(scaled_loss.detach())
            gradient_scaler.scale(scaled_loss).backward()

        gradient_scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), sft_config.gradient_clip_norm)
        gradient_scaler.step(optimizer)
        gradient_scaler.update()
        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        if step % sft_config.logging_interval == 0:
            elapsed = max(time.perf_counter() - step_start, 1e-6)
            tok_per_sec = step_tokens / elapsed
            print(
                f"sft step {step:5d}/{total_optimizer_steps} | "
                f"train_loss {accumulated_loss:.4f} | lr {current_lr:.2e} | {tok_per_sec:,.0f} tok/s"
            )
            if tensorboard_writer is not None:
                tensorboard_writer.add_scalar("train/sft_loss", accumulated_loss, step)
                tensorboard_writer.add_scalar("train/learning_rate", current_lr, step)

        if step > 0 and step % sft_config.evaluation_interval == 0:
            val_loss = evaluate_sft_loss(
                model,
                eval_dataset,
                sft_config.micro_batch_size,
                tokenizer.eot_token,
                sft_config.maximum_sequence_length,
                device,
                autocast_context,
            )
            val_ppl = math.exp(min(val_loss, 20.0))
            print(f"sft eval {step:5d} | val_loss {val_loss:.4f} | perplexity {val_ppl:.2f}")
            if tensorboard_writer is not None:
                tensorboard_writer.add_scalar("validation/sft_loss", val_loss, step)
                tensorboard_writer.add_scalar("validation/sft_perplexity", val_ppl, step)
            if val_loss < best_validation_loss:
                best_validation_loss = val_loss
                save_sft_checkpoint(
                    checkpoint_dir / "best_model.pt",
                    model,
                    model_config,
                    step + 1,
                    best_validation_loss,
                )

        if (step + 1) % sft_config.checkpoint_interval == 0 or (step + 1) == total_optimizer_steps:
            save_sft_checkpoint(
                checkpoint_dir / "latest_checkpoint.pt",
                model,
                model_config,
                step + 1,
                best_validation_loss,
                optimizer=optimizer,
                scheduler=scheduler,
            )
            print(f"Saved resumable SFT checkpoint at step {step + 1} to {checkpoint_dir}.")

    final_val_loss = evaluate_sft_loss(
        model,
        eval_dataset,
        sft_config.micro_batch_size,
        tokenizer.eot_token,
        sft_config.maximum_sequence_length,
        device,
        autocast_context,
    )
    final_ppl = math.exp(min(final_val_loss, 20.0))
    print(f"final sft eval | val_loss {final_val_loss:.4f} | perplexity {final_ppl:.2f}")
    if tensorboard_writer is not None:
        tensorboard_writer.add_scalar("validation/sft_loss", final_val_loss, total_optimizer_steps)
        tensorboard_writer.add_scalar("validation/sft_perplexity", final_ppl, total_optimizer_steps)
        tensorboard_writer.close()
    if final_val_loss < best_validation_loss:
        best_validation_loss = final_val_loss
        save_sft_checkpoint(
            checkpoint_dir / "best_model.pt",
            model,
            model_config,
            total_optimizer_steps,
            best_validation_loss,
        )


if __name__ == "__main__":
    main()
