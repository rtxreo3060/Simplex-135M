"""Unit tests for deterministic validation domain discovery and loss evaluation."""

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate_model import discover_validation_domains, evaluate_domain_loss
from slm.configuration import LanguageModelConfiguration
from slm.transformer import SmallLanguageModel


def test_discover_and_evaluate_validation_domains(tmp_path: Path) -> None:
    domain_a = tmp_path / "domain_a"
    domain_b = tmp_path / "domain_b"
    domain_a.mkdir()
    domain_b.mkdir()

    tokens_a = np.arange(100, dtype=np.uint16) % 128
    tokens_b = (np.arange(100, dtype=np.uint16) * 3) % 128
    tokens_a.tofile(domain_a / "validation_00000.bin")
    tokens_b.tofile(domain_b / "validation_00000.bin")

    domains = discover_validation_domains(tmp_path)
    assert list(domains.keys()) == ["domain_a", "domain_b"]

    config = LanguageModelConfiguration(
        vocabulary_size=128,
        hidden_size=32,
        feed_forward_size=64,
        number_of_layers=2,
        number_of_query_heads=2,
        number_of_key_value_heads=1,
        maximum_sequence_length=32,
        loss_chunk_size=16,
    )
    model = SmallLanguageModel(config).eval()

    loss_first, count_first = evaluate_domain_loss(
        model,
        domains["domain_a"],
        np.uint16,
        sequence_length=16,
        batch_size=2,
        max_batches=2,
        device=torch.device("cpu"),
        autocast_context=nullcontext(),
    )
    loss_second, count_second = evaluate_domain_loss(
        model,
        domains["domain_a"],
        np.uint16,
        sequence_length=16,
        batch_size=2,
        max_batches=2,
        device=torch.device("cpu"),
        autocast_context=nullcontext(),
    )

    assert count_first == count_second == 60
    assert loss_first == loss_second
    assert loss_first > 0.0
