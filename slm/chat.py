"""Shared chat formatting and loss-masking utilities for SFT, DPO, and inference."""

from __future__ import annotations

from collections.abc import Sequence

import tiktoken

ROLE_PREFIXES = {
    "system": "<|system|>\n",
    "user": "<|user|>\n",
    "assistant": "<|assistant|>\n",
}


def encode_chat_turn(
    role: str,
    content: str,
    tokenizer: tiktoken.Encoding,
    include_assistant_eos: bool = True,
) -> tuple[list[int], list[int]]:
    """Encode a single chat turn into (input_ids, target_ids) with -100 on non-assistant tokens."""
    normalized_role = role.strip().lower()
    header = ROLE_PREFIXES.get(normalized_role, f"<|{normalized_role}|>\n")
    header_ids = tokenizer.encode_ordinary(header)
    content_ids = tokenizer.encode_ordinary(content.strip())

    if normalized_role == "assistant":
        reply_ids = content_ids + ([tokenizer.eot_token] if include_assistant_eos else [])
        input_ids = header_ids + reply_ids
        target_ids = ([-100] * len(header_ids)) + reply_ids
        return input_ids, target_ids

    turn_ids = header_ids + content_ids + tokenizer.encode_ordinary("\n")
    return turn_ids, [-100] * len(turn_ids)


def encode_chat_conversation(
    messages: Sequence[dict[str, str]],
    tokenizer: tiktoken.Encoding,
    maximum_sequence_length: int,
) -> tuple[list[int], list[int]] | None:
    """Encode a multi-turn conversation and mask non-assistant tokens with -100.

    Returns None if the truncated sequence contains no supervised assistant tokens.
    """
    input_ids: list[int] = []
    target_ids: list[int] = []

    for message in messages:
        role = str(message.get("role", "")).strip()
        content = str(message.get("content", ""))
        if not role or not content.strip():
            continue
        turn_inputs, turn_targets = encode_chat_turn(role, content, tokenizer)
        input_ids.extend(turn_inputs)
        target_ids.extend(turn_targets)
        if len(input_ids) >= maximum_sequence_length:
            break

    input_ids = input_ids[:maximum_sequence_length]
    target_ids = target_ids[:maximum_sequence_length]

    # SmallLanguageModel shifts targets by 1 (predicting target_ids[1:]), so ensure >= 1 valid target.
    if len(input_ids) < 2 or not any(token != -100 for token in target_ids[1:]):
        return None
    return input_ids, target_ids


def format_chat_prompt(
    messages: Sequence[dict[str, str]],
    tokenizer: tiktoken.Encoding,
) -> list[int]:
    """Encode conversation history ending with the <|assistant|> prompt header for generation."""
    prompt_ids: list[int] = []
    for message in messages:
        role = str(message.get("role", "")).strip()
        content = str(message.get("content", ""))
        if not role or not content.strip():
            continue
        turn_inputs, _ = encode_chat_turn(role, content, tokenizer, include_assistant_eos=True)
        prompt_ids.extend(turn_inputs)

    prompt_ids.extend(tokenizer.encode_ordinary(ROLE_PREFIXES["assistant"]))
    return prompt_ids


def strip_trailing_eot(token_ids: list[int], eot_token_id: int) -> list[int]:
    """Remove trailing end-of-text tokens before decoding generated chat replies."""
    end = len(token_ids)
    while end > 0 and token_ids[end - 1] == eot_token_id:
        end -= 1
    return token_ids[:end]
