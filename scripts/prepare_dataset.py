"""Tokenize a Hugging Face dataset using OpenAI tiktoken into binary train/validation shards."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tokenize a text corpus into numbered binary training and validation shards."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="roneneldan/TinyStories",
        help="Hugging Face dataset identifier (e.g., roneneldan/TinyStories or HuggingFaceFW/fineweb-edu).",
    )
    parser.add_argument("--subset", type=str, default=None, help="Optional dataset config/subset.")
    parser.add_argument("--split", type=str, default="train", help="Dataset split to read.")
    parser.add_argument("--text-column", type=str, default="text", help="Column holding document text.")
    parser.add_argument("--encoding", type=str, default="gpt2", help="tiktoken encoding name.")
    parser.add_argument("--output-directory", type=Path, default=Path("data/pretraining"))
    parser.add_argument(
        "--dataset-folder",
        type=str,
        default=None,
        help="Subfolder under --output-directory so multiple datasets never overwrite each other.",
    )
    parser.add_argument("--tokens-per-shard", type=int, default=50_000_000)
    parser.add_argument("--maximum-tokens", type=int, default=200_000_000)
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.01,
        help="Fraction of documents routed to held-out validation shards.",
    )
    parser.add_argument("--streaming", action="store_true", help="Stream without full disk download.")
    return parser.parse_args()


def flush_shard(
    token_buffer: list[int],
    output_directory: Path,
    prefix: str,
    shard_index: int,
    storage_dtype: np.dtype,
) -> int:
    if not token_buffer:
        return shard_index
    shard_array = np.array(token_buffer, dtype=storage_dtype)
    shard_path = output_directory / f"{prefix}_{shard_index:05d}.bin"
    shard_array.tofile(shard_path)
    return shard_index + 1


def derive_dataset_folder_name(dataset_name: str, subset_name: str | None) -> str:
    safe_dataset = dataset_name.split("/")[-1].replace(" ", "_")
    if subset_name:
        safe_subset = subset_name.replace("/", "_").replace(" ", "_")
        return f"{safe_dataset}__{safe_subset}"
    return safe_dataset


def main() -> None:
    arguments = parse_arguments()
    folder_name = arguments.dataset_folder or derive_dataset_folder_name(
        arguments.dataset, arguments.subset
    )
    target_directory = arguments.output_directory / folder_name
    target_directory.mkdir(parents=True, exist_ok=True)

    tokenizer_encoding = tiktoken.get_encoding(arguments.encoding)
    end_of_text_token_id = tokenizer_encoding.eot_token
    storage_dtype = np.uint16 if tokenizer_encoding.n_vocab <= 65535 else np.uint32

    dataset = load_dataset(
        arguments.dataset,
        name=arguments.subset,
        split=arguments.split,
        streaming=arguments.streaming,
    )

    random_generator = np.random.default_rng(seed=42)
    training_buffer: list[int] = []
    validation_buffer: list[int] = []
    training_shard_index = 0
    validation_shard_index = 0
    total_tokens_written = 0

    for document in tqdm(dataset, desc=f"Tokenizing {arguments.dataset}"):
        document_text = document.get(arguments.text_column, "")
        if not document_text:
            continue

        # Fix vs. video script: explicitly append EOT so documents do not bleed together.
        token_ids = tokenizer_encoding.encode_ordinary(document_text)
        token_ids.append(end_of_text_token_id)
        total_tokens_written += len(token_ids)

        send_to_validation = random_generator.random() < arguments.validation_fraction
        if send_to_validation:
            validation_buffer.extend(token_ids)
            while len(validation_buffer) >= arguments.tokens_per_shard:
                validation_shard_index = flush_shard(
                    validation_buffer[: arguments.tokens_per_shard],
                    target_directory,
                    "validation",
                    validation_shard_index,
                    storage_dtype,
                )
                validation_buffer = validation_buffer[arguments.tokens_per_shard :]
        else:
            training_buffer.extend(token_ids)
            while len(training_buffer) >= arguments.tokens_per_shard:
                training_shard_index = flush_shard(
                    training_buffer[: arguments.tokens_per_shard],
                    target_directory,
                    "train",
                    training_shard_index,
                    storage_dtype,
                )
                training_buffer = training_buffer[arguments.tokens_per_shard :]

        if total_tokens_written >= arguments.maximum_tokens:
            break

    training_shard_index = flush_shard(
        training_buffer, target_directory, "train", training_shard_index, storage_dtype
    )
    validation_shard_index = flush_shard(
        validation_buffer,
        target_directory,
        "validation",
        validation_shard_index,
        storage_dtype,
    )

    print(
        f"Finished tokenizing {total_tokens_written:,} tokens "
        f"({training_shard_index} train shard(s), {validation_shard_index} validation shard(s)) "
        f"into {target_directory}."
    )


if __name__ == "__main__":
    main()
