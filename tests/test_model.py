"""Unit tests verifying Simplex-135M parameter count, forward pass, and KV-cache generation."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from simplex.config import SimplexConfig
from simplex.model import SimplexForCausalLM


def test_135m_parameter_count() -> None:
    cfg = SimplexConfig.from_yaml(Path("configs/model_135m.yaml"))
    model = SimplexForCausalLM(cfg)
    params = model.count_parameters(unique_only=True)
    assert 130_000_000 <= params <= 140_000_000, f"Unexpected parameter count: {params}"


def test_forward_and_generate_shapes() -> None:
    tiny_cfg = SimplexConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = SimplexForCausalLM(tiny_cfg)
    input_ids = torch.randint(0, tiny_cfg.vocab_size, (2, 12))
    out = model(input_ids, labels=input_ids)

    assert out["logits"].shape == (2, 12, tiny_cfg.vocab_size)
    assert out["loss"] is not None
    assert out["loss"].item() > 0.0

    generated = model.generate(input_ids[:1, :4], max_new_tokens=5, temperature=0.0)
    assert generated.shape == (1, 9)
