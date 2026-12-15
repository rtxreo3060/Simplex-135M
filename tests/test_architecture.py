"""Unit tests verifying scalable parameter counts, chunked loss equivalence, and KV generation."""

from pathlib import Path

import torch

from slm.configuration import LanguageModelConfiguration
from slm.transformer import SmallLanguageModel


def test_architecture_parameter_counts() -> None:
    config_135m = LanguageModelConfiguration.from_yaml(Path("configs/architecture_135m.yaml"))
    config_760m = LanguageModelConfiguration.from_yaml(Path("configs/architecture_760m.yaml"))
    config_857m = LanguageModelConfiguration.from_yaml(Path("configs/architecture_857m.yaml"))

    with torch.device("meta"):
        model_135m = SmallLanguageModel(config_135m)
        model_760m = SmallLanguageModel(config_760m)
        model_857m = SmallLanguageModel(config_857m)

    assert 130_000_000 <= model_135m.count_parameters() <= 140_000_000
    assert 750_000_000 <= model_760m.count_parameters() <= 770_000_000
    assert 850_000_000 <= model_857m.count_parameters() <= 865_000_000


def test_chunked_loss_matches_full_cross_entropy_and_kv_generation() -> None:
    small_config = LanguageModelConfiguration(
        vocabulary_size=256,
        hidden_size=64,
        feed_forward_size=128,
        number_of_layers=2,
        number_of_query_heads=4,
        number_of_key_value_heads=2,
        maximum_sequence_length=64,
        loss_chunk_size=0,
    )
    model_full = SmallLanguageModel(small_config)

    chunked_config = LanguageModelConfiguration(**{**small_config.__dict__, "loss_chunk_size": 7})
    model_chunked = SmallLanguageModel(chunked_config)
    model_chunked.load_state_dict(model_full.state_dict())

    input_tokens = torch.randint(0, small_config.vocabulary_size, (2, 16))
    full_loss = model_full(input_tokens, target_token_ids=input_tokens)["loss"]
    chunked_loss = model_chunked(input_tokens, target_token_ids=input_tokens)["loss"]

    assert torch.allclose(full_loss, chunked_loss, atol=1e-5)

    generated = model_chunked.generate(input_tokens[:1, :5], maximum_new_tokens=6, temperature=0.0)
    assert generated.shape == (1, 11)
