"""Deterministic per-domain perplexity, GPU speed/VRAM, and qualitative evaluation."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import tiktoken
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from slm.configuration import LanguageModelConfiguration
from slm.transformer import SmallLanguageModel

DEFAULT_SAMPLE_PROMPTS = [
    "Photosynthesis is the process by which",
    "def fibonacci(n: int) -> list[int]:\n",
    "To solve the equation 3x + 7 = 22, we",
    "Once upon a time, in a quiet village,",
]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained SmallLanguageModel checkpoint on validation shards and GPU speed."
    )
    parser.add_argument("--config", type=Path, required=True, help="Architecture YAML path.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        nargs="+",
        required=True,
        help="One or more checkpoint .pt files to evaluate and compare.",
    )
    parser.add_argument(
        "--validation-directory",
        type=Path,
        default=Path("data/pretraining"),
        help="Root directory containing validation_*.bin shards (grouped by subfolder).",
    )
    parser.add_argument("--sequence-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--max-batches-per-domain",
        type=int,
        default=50,
        help="Maximum sequential validation batches evaluated per dataset domain.",
    )
    parser.add_argument("--encoding", type=str, default="gpt2")
    parser.add_argument("--generation-tokens", type=int, default=128)
    parser.add_argument("--generation-runs", type=int, default=3)
    parser.add_argument("--skip-prompts", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def discover_validation_domains(validation_root: Path) -> dict[str, list[Path]]:
    """Group validation_*.bin shards by dataset subfolder (or root name if flat)."""
    domains: dict[str, list[Path]] = {}
    root_shards = sorted(validation_root.glob("validation_*.bin"))
    if root_shards:
        domains[validation_root.name] = root_shards

    for child in sorted(validation_root.iterdir()):
        if not child.is_dir():
            continue
        shards = sorted(child.rglob("validation_*.bin"))
        if shards:
            domains[child.name] = shards
    return domains


@torch.inference_mode()
def evaluate_domain_loss(
    model: SmallLanguageModel,
    shard_paths: list[Path],
    storage_dtype: np.dtype,
    sequence_length: int,
    batch_size: int,
    max_batches: int,
    device: torch.device,
    autocast_context: object,
) -> tuple[float, int]:
    """Evaluate sequential, non-overlapping windows deterministically across validation shards."""
    stride = sequence_length
    windows: list[np.ndarray] = []

    for shard_path in shard_paths:
        tokens = np.memmap(shard_path, dtype=storage_dtype, mode="r")
        limit = len(tokens) - sequence_length - 1
        for start in range(0, max(0, limit), stride):
            windows.append(tokens[start : start + sequence_length].astype(np.int64))
            if len(windows) >= max_batches * batch_size:
                break
        if len(windows) >= max_batches * batch_size:
            break

    if not windows:
        return float("nan"), 0

    losses: list[float] = []
    tokens_evaluated = 0
    for batch_start in range(0, len(windows), batch_size):
        batch_slice = windows[batch_start : batch_start + batch_size]
        batch_tensor = torch.from_numpy(np.stack(batch_slice))
        if device.type == "cuda":
            batch_tensor = batch_tensor.pin_memory().to(device, non_blocking=True)
        else:
            batch_tensor = batch_tensor.to(device)
        with autocast_context:
            outputs = model(batch_tensor, target_token_ids=batch_tensor)
        losses.append(float(outputs["loss"].item()) * len(batch_slice))
        tokens_evaluated += len(batch_slice) * (sequence_length - 1)

    total_samples = len(windows)
    return sum(losses) / total_samples, tokens_evaluated


@torch.inference_mode()
def benchmark_generation_speed(
    model: SmallLanguageModel,
    tokenizer: tiktoken.Encoding,
    device: torch.device,
    generation_tokens: int,
    generation_runs: int,
) -> dict[str, float]:
    """Measure KV-cached generation throughput (tok/s), latency, and peak VRAM."""
    prompt_ids = tokenizer.encode_ordinary("Explain how neural networks learn from data:")
    input_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)

    # Warmup run before timing CUDA kernels.
    _ = model.generate(input_tensor, maximum_new_tokens=16, temperature=0.0)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    total_new_tokens = 0
    total_seconds = 0.0
    for _ in range(generation_runs):
        start_time = time.perf_counter()
        output = model.generate(
            input_tensor,
            maximum_new_tokens=generation_tokens,
            temperature=0.0,
            end_of_sequence_token_id=None,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        total_seconds += time.perf_counter() - start_time
        total_new_tokens += int(output.shape[1] - input_tensor.shape[1])

    tokens_per_second = total_new_tokens / max(total_seconds, 1e-6)
    ms_per_token = (total_seconds * 1000.0) / max(total_new_tokens, 1)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )
    return {
        "tokens_per_second": tokens_per_second,
        "ms_per_token": ms_per_token,
        "peak_vram_mb": peak_vram_mb,
    }


def evaluate_checkpoint(
    checkpoint_path: Path,
    model_config: LanguageModelConfiguration,
    domains: dict[str, list[Path]],
    tokenizer: tiktoken.Encoding,
    arguments: argparse.Namespace,
    device: torch.device,
    compute_dtype: torch.dtype,
    autocast_context: object,
) -> dict[str, object]:
    """Load one checkpoint and run perplexity, speed, and prompt evaluations."""
    storage_dtype = np.uint16 if model_config.vocabulary_size <= 65535 else np.uint32
    model = SmallLanguageModel(model_config).to(device=device, dtype=compute_dtype).eval()

    checkpoint_data = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state_dict = checkpoint_data.get("model_state_dict", checkpoint_data)
    model.load_state_dict(state_dict)

    checkpoint_step = checkpoint_data.get("step") if isinstance(checkpoint_data, dict) else None
    file_size_mb = checkpoint_path.stat().st_size / (1024.0 * 1024.0)

    print(f"\n=== Evaluating: {checkpoint_path} (step={checkpoint_step}, {file_size_mb:.2f} MB) ===")
    domain_metrics: dict[str, dict[str, float]] = {}
    valid_losses: list[float] = []

    for domain_name, shards in domains.items():
        loss_value, evaluated_tokens = evaluate_domain_loss(
            model,
            shards,
            storage_dtype,
            arguments.sequence_length,
            arguments.batch_size,
            arguments.max_batches_per_domain,
            device,
            autocast_context,
        )
        perplexity = math.exp(min(loss_value, 20.0)) if not math.isnan(loss_value) else float("nan")
        domain_metrics[domain_name] = {
            "val_loss": loss_value,
            "perplexity": perplexity,
            "evaluated_tokens": float(evaluated_tokens),
        }
        if not math.isnan(loss_value):
            valid_losses.append(loss_value)
        print(
            f"  {domain_name:30s} | val_loss {loss_value:6.4f} | "
            f"PPL {perplexity:7.2f} | tokens {evaluated_tokens:,}"
        )

    macro_loss = sum(valid_losses) / max(1, len(valid_losses))
    macro_ppl = math.exp(min(macro_loss, 20.0))
    print(f"  {'MACRO AVERAGE':30s} | val_loss {macro_loss:6.4f} | PPL {macro_ppl:7.2f}")

    speed_metrics = benchmark_generation_speed(
        model, tokenizer, device, arguments.generation_tokens, arguments.generation_runs
    )
    print(
        f"  GPU speed: {speed_metrics['tokens_per_second']:.1f} tok/s "
        f"({speed_metrics['ms_per_token']:.2f} ms/tok) | "
        f"peak VRAM: {speed_metrics['peak_vram_mb']:.1f} MB"
    )

    samples: dict[str, str] = {}
    if not arguments.skip_prompts:
        print("\n  Sample completions:")
        for prompt_text in DEFAULT_SAMPLE_PROMPTS:
            prompt_ids = tokenizer.encode_ordinary(prompt_text)
            input_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
            output_tensor = model.generate(
                input_tensor,
                maximum_new_tokens=80,
                temperature=0.7,
                top_k=40,
                end_of_sequence_token_id=tokenizer.eot_token,
            )
            completion = tokenizer.decode(output_tensor[0, len(prompt_ids) :].tolist())
            samples[prompt_text] = completion
            print(f"    Prompt: {prompt_text!r}")
            print(f"    Output: {completion.strip()[:260]}\n")

    return {
        "checkpoint": str(checkpoint_path),
        "step": checkpoint_step,
        "parameters": model.count_parameters(),
        "file_size_mb": round(file_size_mb, 2),
        "macro_val_loss": round(macro_loss, 4),
        "macro_perplexity": round(macro_ppl, 2),
        "domains": domain_metrics,
        "speed": speed_metrics,
        "samples": samples,
    }


def main() -> None:
    arguments = parse_arguments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    compute_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    autocast_context = (
        nullcontext()
        if device.type == "cpu"
        else torch.amp.autocast(device_type="cuda", dtype=compute_dtype)
    )

    model_config = LanguageModelConfiguration.from_yaml(arguments.config)
    domains = discover_validation_domains(arguments.validation_directory)
    if not domains:
        raise FileNotFoundError(
            f"No validation_*.bin shards found under {arguments.validation_directory}."
        )

    tokenizer = tiktoken.get_encoding(arguments.encoding)
    results = [
        evaluate_checkpoint(
            checkpoint_path,
            model_config,
            domains,
            tokenizer,
            arguments,
            device,
            compute_dtype,
            autocast_context,
        )
        for checkpoint_path in arguments.checkpoint
    ]

    if arguments.output_json is not None:
        arguments.output_json.parent.mkdir(parents=True, exist_ok=True)
        arguments.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation report to {arguments.output_json}.")


if __name__ == "__main__":
    main()
