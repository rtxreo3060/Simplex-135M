"""Tokenize pre-training corpora (TinyStories or FineWeb-Edu) into binary uint16 shards."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from simplex.tokenizer import DEFAULT_TOKENIZER_ID, load_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare tokenized binary shards for pre-training.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="roneneldan/TinyStories",
        help="HuggingFace dataset ID (e.g., roneneldan/TinyStories or HuggingFaceFW/fineweb-edu).",
    )
    parser.add_argument("--name", type=str, default=None, help="Optional dataset config name.")
    parser.add_argument("--split", type=str, default="train", help="Dataset split to stream/load.")
    parser.add_argument("--text-column", type=str, default="text", help="Text field name.")
    parser.add_argument("--tokenizer", type=str, default=DEFAULT_TOKENIZER_ID)
    parser.add_argument("--output-dir", type=Path, default=Path("data/pretrain"))
    parser.add_argument("--shard-size", type=int, default=10_000_000, help="Tokens per shard.")
    parser.add_argument("--max-tokens", type=int, default=100_000_000, help="Total token cap.")
    parser.add_argument("--streaming", action="store_true", help="Stream dataset without full download.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(args.tokenizer)
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer must define an eos_token_id.")

    ds = load_dataset(args.dataset, name=args.name, split=args.split, streaming=args.streaming)

    buffer: list[int] = []
    shard_idx = 0
    total_tokens = 0

    for row in tqdm(ds, desc=f"Tokenizing {args.dataset}"):
        text = row.get(args.text_column, "")
        if not text:
            continue
        tokens = tokenizer.encode(text, add_special_tokens=False)
        tokens.append(eos_id)
        buffer.extend(tokens)
        total_tokens += len(tokens)

        while len(buffer) >= args.shard_size:
            shard = np.array(buffer[: args.shard_size], dtype=np.uint16)
            shard_path = args.output_dir / f"shard_{shard_idx:05d}.bin"
            shard.tofile(shard_path)
            buffer = buffer[args.shard_size :]
            shard_idx += 1

        if total_tokens >= args.max_tokens:
            break

    if buffer:
        shard = np.array(buffer, dtype=np.uint16)
        shard.tofile(args.output_dir / f"shard_{shard_idx:05d}.bin")
        shard_idx += 1

    print(f"Wrote {total_tokens:,} tokens across {shard_idx} shard(s) to {args.output_dir}.")


if __name__ == "__main__":
    main()
