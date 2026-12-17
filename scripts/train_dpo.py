"""Direct Preference Optimization (DPO) with precomputed reference log-probabilities."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import tiktoken
import torch
from datasets import load_dataset
from torch.nn import functional
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from slm.chat import encode_chat_conversation
from slm.configuration import DpoConfiguration, LanguageModelConfiguration
from slm.training import (
    build_optimizer,
    collate_masked_sequences,
    resolve_precision_context,
    save_training_checkpoint,
)
from slm.transformer import SmallLanguageModel


class PackedPreferenceDataset:
    """Memory-compact preference dataset storing (chosen, rejected) sequences and ref logps."""

    def __init__(
        self,
        chosen_inputs: torch.Tensor,
        chosen_targets: torch.Tensor,
        chosen_offsets: torch.Tensor,
        rejected_inputs: torch.Tensor,
        rejected_targets: torch.Tensor,
        rejected_offsets: torch.Tensor,
        ref_chosen_logps: torch.Tensor,
        ref_rejected_logps: torch.Tensor,
    ) -> None:
        self.chosen_inputs = chosen_inputs
        self.chosen_targets = chosen_targets
        self.chosen_offsets = chosen_offsets
        self.rejected_inputs = rejected_inputs
        self.rejected_targets = rejected_targets
        self.rejected_offsets = rejected_offsets
        self.ref_chosen_logps = ref_chosen_logps
        self.ref_rejected_logps = ref_rejected_logps
        chosen_lens = (chosen_offsets[1:] - chosen_offsets[:-1]).tolist()
        rejected_lens = (rejected_offsets[1:] - rejected_offsets[:-1]).tolist()
        self.max_lengths = [max(c, r) for c, r in zip(chosen_lens, rejected_lens)]

    def __len__(self) -> int:
        return len(self.ref_chosen_logps)

    def get_pair(
        self, index: int
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor], float, float]:
        c_start, c_end = int(self.chosen_offsets[index]), int(self.chosen_offsets[index + 1])
        r_start, r_end = int(self.rejected_offsets[index]), int(self.rejected_offsets[index + 1])
        return (
            (self.chosen_inputs[c_start:c_end], self.chosen_targets[c_start:c_end]),
            (self.rejected_inputs[r_start:r_end], self.rejected_targets[r_start:r_end]),
            float(self.ref_chosen_logps[index]),
            float(self.ref_rejected_logps[index]),
        )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Direct Preference Optimization (DPO).")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/dpo_135m_ultrafeedback.yaml"),
        help="Path to DPO YAML configuration.",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Optional override for SFT checkpoint path.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional DPO checkpoint to resume training from.",
    )
    return parser.parse_args()


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute closed-form DPO loss, reward accuracy, and preference margin."""
    policy_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = beta * (policy_logratios - ref_logratios)
    loss = -functional.logsigmoid(logits).mean()
    accuracy = (logits > 0).float().mean()
    margin = logits.mean()
    return loss, accuracy, margin


def _cache_file_path(
    cache_directory: Path,
    dataset_name: str,
    split: str,
    max_examples: int,
    max_sequence_length: int,
    encoding: str,
    reference_tag: str,
) -> Path:
    safe_ds = dataset_name.split("/")[-1].replace(" ", "_")
    return (
        cache_directory
        / f"{safe_ds}_{split}_{max_examples}_seq{max_sequence_length}_{encoding}_{reference_tag}.pt"
    )


@torch.inference_mode()
def _score_reference_split(
    ref_model: SmallLanguageModel,
    chosen_examples: list[tuple[list[int], list[int]]],
    rejected_examples: list[tuple[list[int], list[int]]],
    batch_size: int,
    pad_token_id: int,
    max_sequence_length: int,
    device: torch.device,
    autocast_context: object,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute frozen SFT reference log-probabilities for all preference pairs."""
    ref_model.eval()
    n_examples = len(chosen_examples)
    order = sorted(
        range(n_examples),
        key=lambda i: max(len(chosen_examples[i][0]), len(rejected_examples[i][0])),
    )
    chosen_out = torch.empty(n_examples, dtype=torch.float32)
    rejected_out = torch.empty(n_examples, dtype=torch.float32)

    for start in tqdm(range(0, n_examples, batch_size), desc="Scoring frozen reference pairs"):
        batch_indices = order[start : min(start + batch_size, n_examples)]
        c_batch = [
            (
                torch.tensor(chosen_examples[i][0], dtype=torch.int32),
                torch.tensor(chosen_examples[i][1], dtype=torch.int32),
            )
            for i in batch_indices
        ]
        r_batch = [
            (
                torch.tensor(rejected_examples[i][0], dtype=torch.int32),
                torch.tensor(rejected_examples[i][1], dtype=torch.int32),
            )
            for i in batch_indices
        ]
        c_in, c_tgt = collate_masked_sequences(c_batch, pad_token_id, max_sequence_length, device)
        r_in, r_tgt = collate_masked_sequences(r_batch, pad_token_id, max_sequence_length, device)
        with autocast_context:
            c_lp = ref_model.compute_sequence_log_probabilities(c_in, c_tgt).cpu().float()
            r_lp = ref_model.compute_sequence_log_probabilities(r_in, r_tgt).cpu().float()
        idx_tensor = torch.tensor(batch_indices, dtype=torch.long)
        chosen_out[idx_tensor] = c_lp
        rejected_out[idx_tensor] = r_lp

    return chosen_out, rejected_out


def _pack_sequences(examples: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flat_in: list[int] = []
    flat_tgt: list[int] = []
    offsets = [0]
    for inp, tgt in examples:
        flat_in.extend(inp)
        flat_tgt.extend(tgt)
        offsets.append(len(flat_in))
    return (
        torch.tensor(flat_in, dtype=torch.int32),
        torch.tensor(flat_tgt, dtype=torch.int32),
        torch.tensor(offsets, dtype=torch.int64),
    )


def build_or_load_dpo_split(
    dpo_config: DpoConfiguration,
    model_config: LanguageModelConfiguration,
    split: str,
    max_examples: int,
    init_path: Path,
    tokenizer: tiktoken.Encoding,
    device: torch.device,
    compute_dtype: torch.dtype,
    autocast_context: object,
) -> PackedPreferenceDataset:
    """Load cached preference pairs + ref log-probs, or stream and precompute them."""
    cache_dir = Path(dpo_config.cache_directory)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ref_tag = f"{init_path.parent.name}_{init_path.stem}"
    cache_path = _cache_file_path(
        cache_dir,
        dpo_config.dataset_name,
        split,
        max_examples,
        dpo_config.maximum_sequence_length,
        dpo_config.encoding,
        ref_tag,
    )
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        dataset = PackedPreferenceDataset(**payload)
        print(f"Loaded cached DPO {split} split ({len(dataset):,} pairs) from {cache_path}.")
        return dataset

    stream = load_dataset(dpo_config.dataset_name, split=split, streaming=True)
    chosen_examples: list[tuple[list[int], list[int]]] = []
    rejected_examples: list[tuple[list[int], list[int]]] = []

    for row in tqdm(stream, desc=f"Tokenizing DPO {split} ({dpo_config.dataset_name})"):
        chosen_msgs = row.get("chosen")
        rejected_msgs = row.get("rejected")
        if not chosen_msgs or not rejected_msgs:
            continue
        chosen_enc = encode_chat_conversation(
            chosen_msgs, tokenizer, dpo_config.maximum_sequence_length
        )
        rejected_enc = encode_chat_conversation(
            rejected_msgs, tokenizer, dpo_config.maximum_sequence_length
        )
        if chosen_enc is None or rejected_enc is None:
            continue
        chosen_examples.append(chosen_enc)
        rejected_examples.append(rejected_enc)
        if len(chosen_examples) >= max_examples:
            break

    if not chosen_examples:
        raise RuntimeError(f"No valid DPO pairs extracted from {dpo_config.dataset_name} ({split}).")

    ref_model = SmallLanguageModel(model_config).to(device=device, dtype=compute_dtype).eval()
    ref_ckpt = torch.load(init_path, map_location=device, weights_only=True)
    ref_model.load_state_dict(ref_ckpt.get("model_state_dict", ref_ckpt))

    score_batch_size = 4 if dpo_config.use_gradient_checkpointing else 16
    ref_chosen_logps, ref_rejected_logps = _score_reference_split(
        ref_model,
        chosen_examples,
        rejected_examples,
        score_batch_size,
        tokenizer.eot_token,
        dpo_config.maximum_sequence_length,
        device,
        autocast_context,
    )
    del ref_model, ref_ckpt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    c_in, c_tgt, c_off = _pack_sequences(chosen_examples)
    r_in, r_tgt, r_off = _pack_sequences(rejected_examples)
    payload = {
        "chosen_inputs": c_in,
        "chosen_targets": c_tgt,
        "chosen_offsets": c_off,
        "rejected_inputs": r_in,
        "rejected_targets": r_tgt,
        "rejected_offsets": r_off,
        "ref_chosen_logps": ref_chosen_logps,
        "ref_rejected_logps": ref_rejected_logps,
    }
    torch.save(payload, cache_path)
    print(f"Cached {len(chosen_examples):,} DPO {split} pairs + ref logps to {cache_path}.")
    return PackedPreferenceDataset(**payload)


def collate_preference_batch(
    dataset: PackedPreferenceDataset,
    indices: list[int],
    pad_token_id: int,
    max_sequence_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate chosen/rejected sequences and precomputed reference log-probabilities."""
    pairs = [dataset.get_pair(idx) for idx in indices]
    chosen_in, chosen_tgt = collate_masked_sequences(
        [p[0] for p in pairs], pad_token_id, max_sequence_length, device
    )
    rejected_in, rejected_tgt = collate_masked_sequences(
        [p[1] for p in pairs], pad_token_id, max_sequence_length, device
    )
    ref_chosen = torch.tensor([p[2] for p in pairs], dtype=torch.float32, device=device)
    ref_rejected = torch.tensor([p[3] for p in pairs], dtype=torch.float32, device=device)
    return chosen_in, chosen_tgt, rejected_in, rejected_tgt, ref_chosen, ref_rejected


def build_dpo_microbatches(
    dataset: PackedPreferenceDataset,
    micro_batch_size: int,
    random_generator: np.random.Generator,
) -> list[list[int]]:
    """Shuffle and length-bucket preference pairs to minimize padding waste."""
    shuffled = random_generator.permutation(len(dataset)).tolist()
    pool_size = micro_batch_size * 32
    microbatches: list[list[int]] = []

    for pool_start in range(0, len(shuffled), pool_size):
        pool = shuffled[pool_start : pool_start + pool_size]
        pool.sort(key=lambda idx: dataset.max_lengths[idx])
        for batch_start in range(0, len(pool), micro_batch_size):
            batch = pool[batch_start : batch_start + micro_batch_size]
            if len(batch) == micro_batch_size:
                microbatches.append(batch)

    order = random_generator.permutation(len(microbatches))
    return [microbatches[i] for i in order]


@torch.inference_mode()
def evaluate_dpo(
    model: SmallLanguageModel,
    eval_dataset: PackedPreferenceDataset,
    batch_size: int,
    pad_token_id: int,
    max_sequence_length: int,
    beta: float,
    device: torch.device,
    autocast_context: object,
) -> tuple[float, float]:
    """Evaluate held-out DPO loss and preference accuracy deterministically."""
    model.eval()
    losses: list[float] = []
    accuracies: list[float] = []

    for start in range(0, len(eval_dataset), batch_size):
        indices = list(range(start, min(start + batch_size, len(eval_dataset))))
        c_in, c_tgt, r_in, r_tgt, ref_c, ref_r = collate_preference_batch(
            eval_dataset, indices, pad_token_id, max_sequence_length, device
        )
        with autocast_context:
            pol_c = model.compute_sequence_log_probabilities(c_in, c_tgt)
            pol_r = model.compute_sequence_log_probabilities(r_in, r_tgt)
        loss, acc, _ = compute_dpo_loss(pol_c, pol_r, ref_c, ref_r, beta)
        losses.append(float(loss.item()) * len(indices))
        accuracies.append(float(acc.item()) * len(indices))

    model.train()
    total = max(1, len(eval_dataset))
    return sum(losses) / total, sum(accuracies) / total


def main() -> None:
    arguments = parse_arguments()
    dpo_config = DpoConfiguration.from_yaml(arguments.config)
    model_config = LanguageModelConfiguration.from_yaml(dpo_config.architecture_config_path)

    torch.manual_seed(dpo_config.random_seed)
    random_generator = np.random.default_rng(dpo_config.random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = tiktoken.get_encoding(dpo_config.encoding)
    init_path = arguments.init_from or Path(dpo_config.init_checkpoint_path)

    compute_dtype, gradient_scaler, autocast_context = resolve_precision_context(
        dpo_config.model_precision, device
    )

    train_dataset = build_or_load_dpo_split(
        dpo_config,
        model_config,
        dpo_config.train_split,
        dpo_config.max_train_examples,
        init_path,
        tokenizer,
        device,
        compute_dtype,
        autocast_context,
    )
    eval_dataset = build_or_load_dpo_split(
        dpo_config,
        model_config,
        dpo_config.eval_split,
        dpo_config.max_eval_examples,
        init_path,
        tokenizer,
        device,
        compute_dtype,
        autocast_context,
    )

    model = SmallLanguageModel(model_config).to(device=device, dtype=compute_dtype)
    if dpo_config.use_gradient_checkpointing:
        model.enable_gradient_checkpointing()

    optimizer = build_optimizer(
        model,
        dpo_config.optimizer_type,
        dpo_config.learning_rate,
        dpo_config.weight_decay,
        dpo_config.adam_beta1,
        dpo_config.adam_beta2,
    )

    all_microbatches = [
        batch
        for _ in range(dpo_config.epochs)
        for batch in build_dpo_microbatches(
            train_dataset, dpo_config.micro_batch_size, random_generator
        )
    ]
    total_optimizer_steps = len(all_microbatches) // dpo_config.gradient_accumulation_steps
    if total_optimizer_steps == 0:
        raise ValueError("Not enough DPO pairs for one optimizer step.")

    warmup_steps = max(1, int(total_optimizer_steps * dpo_config.warmup_ratio))
    warmup_scheduler = LinearLR(optimizer, start_factor=0.05, total_iters=warmup_steps)
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(1, total_optimizer_steps - warmup_steps),
        eta_min=dpo_config.minimum_learning_rate,
    )
    scheduler = SequentialLR(
        optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_steps]
    )

    checkpoint_dir = Path(dpo_config.checkpoint_directory)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    starting_step = 0
    best_eval_loss = float("inf")

    if arguments.resume is not None:
        ckpt = torch.load(arguments.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        starting_step = int(ckpt["step"])
        best_eval_loss = float(ckpt.get("best_validation_loss", float("inf")))
        print(f"Resumed DPO from {arguments.resume} at step {starting_step}/{total_optimizer_steps}.")
    else:
        ckpt = torch.load(init_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        print(
            f"Initialized DPO policy from {init_path} "
            f"({len(train_dataset):,} train / {len(eval_dataset):,} eval pairs, "
            f"{total_optimizer_steps:,} optimizer steps)."
        )

    tensorboard_writer = None
    if dpo_config.use_tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        tensorboard_writer = SummaryWriter(log_dir=str(checkpoint_dir / "tensorboard"))

    model.train()
    grad_accum = dpo_config.gradient_accumulation_steps

    for step in range(starting_step, total_optimizer_steps):
        step_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_acc = 0.0
        accum_margin = 0.0
        step_tokens = 0

        batch_offset = step * grad_accum
        for micro_idx in range(grad_accum):
            indices = all_microbatches[batch_offset + micro_idx]
            c_in, c_tgt, r_in, r_tgt, ref_c, ref_r = collate_preference_batch(
                train_dataset,
                indices,
                tokenizer.eot_token,
                dpo_config.maximum_sequence_length,
                device,
            )
            step_tokens += int(c_in.numel() + r_in.numel())
            with autocast_context:
                pol_c = model.compute_sequence_log_probabilities(c_in, c_tgt)
                pol_r = model.compute_sequence_log_probabilities(r_in, r_tgt)
                loss, acc, margin = compute_dpo_loss(pol_c, pol_r, ref_c, ref_r, dpo_config.beta)
                scaled_loss = loss / grad_accum
            accum_loss += float(scaled_loss.detach())
            accum_acc += float(acc.detach()) / grad_accum
            accum_margin += float(margin.detach()) / grad_accum
            gradient_scaler.scale(scaled_loss).backward()

        gradient_scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), dpo_config.gradient_clip_norm)
        gradient_scaler.step(optimizer)
        gradient_scaler.update()
        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        if step % dpo_config.logging_interval == 0:
            elapsed = max(time.perf_counter() - step_start, 1e-6)
            tok_per_sec = step_tokens / elapsed
            print(
                f"dpo step {step:5d}/{total_optimizer_steps} | loss {accum_loss:.4f} | "
                f"acc {accum_acc:.3f} | margin {accum_margin:+.3f} | "
                f"lr {current_lr:.2e} | {tok_per_sec:,.0f} tok/s"
            )
            if tensorboard_writer is not None:
                tensorboard_writer.add_scalar("train/dpo_loss", accum_loss, step)
                tensorboard_writer.add_scalar("train/reward_accuracy", accum_acc, step)
                tensorboard_writer.add_scalar("train/reward_margin", accum_margin, step)
                tensorboard_writer.add_scalar("train/learning_rate", current_lr, step)

        if step > 0 and step % dpo_config.evaluation_interval == 0:
            val_loss, val_acc = evaluate_dpo(
                model,
                eval_dataset,
                dpo_config.micro_batch_size,
                tokenizer.eot_token,
                dpo_config.maximum_sequence_length,
                dpo_config.beta,
                device,
                autocast_context,
            )
            print(f"dpo eval {step:5d} | val_loss {val_loss:.4f} | val_acc {val_acc:.3f}")
            if tensorboard_writer is not None:
                tensorboard_writer.add_scalar("validation/dpo_loss", val_loss, step)
                tensorboard_writer.add_scalar("validation/reward_accuracy", val_acc, step)
            if val_loss < best_eval_loss:
                best_eval_loss = val_loss
                save_training_checkpoint(
                    checkpoint_dir / "best_model.pt", model, model_config, step + 1, best_eval_loss
                )

        if (step + 1) % dpo_config.checkpoint_interval == 0 or (step + 1) == total_optimizer_steps:
            save_training_checkpoint(
                checkpoint_dir / "latest_checkpoint.pt",
                model,
                model_config,
                step + 1,
                best_eval_loss,
                optimizer=optimizer,
                scheduler=scheduler,
            )
            print(f"Saved resumable DPO checkpoint at step {step + 1} to {checkpoint_dir}.")

    final_loss, final_acc = evaluate_dpo(
        model,
        eval_dataset,
        dpo_config.micro_batch_size,
        tokenizer.eot_token,
        dpo_config.maximum_sequence_length,
        dpo_config.beta,
        device,
        autocast_context,
    )
    print(f"final dpo eval | val_loss {final_loss:.4f} | val_acc {final_acc:.3f}")
    if tensorboard_writer is not None:
        tensorboard_writer.add_scalar("validation/dpo_loss", final_loss, total_optimizer_steps)
        tensorboard_writer.add_scalar("validation/reward_accuracy", final_acc, total_optimizer_steps)
        tensorboard_writer.close()
    if final_loss < best_eval_loss:
        best_eval_loss = final_loss
        save_training_checkpoint(
            checkpoint_dir / "best_model.pt",
            model,
            model_config,
            total_optimizer_steps,
            best_eval_loss,
        )


if __name__ == "__main__":
    main()
