"""Unit tests for SFT chat encoding, -100 loss masking, dynamic collation, and step update."""

import tiktoken
import torch

from scripts.train_sft import (
    PackedChatDataset,
    build_epoch_microbatches,
    collate_sft_batch,
)
from slm.chat import encode_chat_conversation, format_chat_prompt, strip_trailing_eot
from slm.configuration import LanguageModelConfiguration, SftConfiguration
from slm.transformer import SmallLanguageModel


def test_chat_encoding_masks_only_non_assistant_tokens() -> None:
    tokenizer = tiktoken.get_encoding("gpt2")
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4"},
    ]
    encoded = encode_chat_conversation(messages, tokenizer, maximum_sequence_length=128)
    assert encoded is not None
    input_ids, target_ids = encoded

    assert len(input_ids) == len(target_ids)
    assert input_ids[-1] == tokenizer.eot_token
    assert target_ids[-1] == tokenizer.eot_token

    header_len = len(format_chat_prompt(messages[:-1], tokenizer))
    assert all(token == -100 for token in target_ids[:header_len])
    assert all(token != -100 for token in target_ids[header_len:])


def test_packed_dataset_collation_and_sft_step() -> None:
    tokenizer = tiktoken.get_encoding("gpt2")
    examples = [
        encode_chat_conversation(
            [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
            tokenizer,
            maximum_sequence_length=64,
        ),
        encode_chat_conversation(
            [
                {"role": "user", "content": "Name one color."},
                {"role": "assistant", "content": "Blue."},
            ],
            tokenizer,
            maximum_sequence_length=64,
        ),
    ]
    assert all(ex is not None for ex in examples)

    flat_in: list[int] = []
    flat_tgt: list[int] = []
    offsets = [0]
    for inp, tgt in examples:
        assert inp is not None and tgt is not None
        flat_in.extend(inp)
        flat_tgt.extend(tgt)
        offsets.append(len(flat_in))

    dataset = PackedChatDataset(
        torch.tensor(flat_in, dtype=torch.int32),
        torch.tensor(flat_tgt, dtype=torch.int32),
        torch.tensor(offsets, dtype=torch.int64),
    )
    batch_in, batch_tgt = collate_sft_batch(
        dataset, [0, 1], tokenizer.eot_token, max_sequence_length=128, device=torch.device("cpu")
    )
    assert batch_in.shape == batch_tgt.shape
    assert batch_in.shape[1] % 64 == 0
    assert (batch_tgt[:, -1] == -100).all()

    small_cfg = LanguageModelConfiguration(
        vocabulary_size=50304,
        hidden_size=32,
        feed_forward_size=64,
        number_of_layers=2,
        number_of_query_heads=2,
        number_of_key_value_heads=1,
        maximum_sequence_length=128,
        loss_chunk_size=16,
    )
    model = SmallLanguageModel(small_cfg)
    outputs = model(batch_in, target_token_ids=batch_tgt)
    assert outputs["loss"].item() > 0.0
    outputs["loss"].backward()


def test_strip_trailing_eot_and_config_load() -> None:
    assert strip_trailing_eot([1, 2, 50256, 50256], 50256) == [1, 2]
    cfg = SftConfiguration.from_yaml("configs/sft_135m_smoltalk.yaml")
    assert cfg.epochs == 2
    cfg_857 = SftConfiguration.from_yaml("configs/sft_857m_smoltalk.yaml")
    assert cfg_857.use_gradient_checkpointing is True


def test_build_epoch_microbatches_count() -> None:
    import numpy as np

    dataset = PackedChatDataset(
        torch.arange(40, dtype=torch.int32),
        torch.arange(40, dtype=torch.int32),
        torch.tensor([0, 10, 20, 30, 40], dtype=torch.int64),
    )
    batches = build_epoch_microbatches(dataset, micro_batch_size=2, random_generator=np.random.default_rng(0))
    assert len(batches) == 2
