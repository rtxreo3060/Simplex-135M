"""Tokenizer loading helper compatible with SmolLM / HuggingFace BPE tokenizers."""

from __future__ import annotations

from typing import Optional

from transformers import AutoTokenizer, PreTrainedTokenizerBase

DEFAULT_TOKENIZER_ID = "HuggingFaceTB/SmolLM2-135M"


def load_tokenizer(
    name_or_path: str = DEFAULT_TOKENIZER_ID,
    pad_token: Optional[str] = None,
) -> PreTrainedTokenizerBase:
    """Load a HuggingFace tokenizer and ensure a pad token is configured."""
    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    if tokenizer.pad_token is None:
        if pad_token is not None:
            tokenizer.pad_token = pad_token
        elif tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
    return tokenizer
