"""Unit tests for chunked sequence log-probabilities and DPO preference loss."""

import math

import torch
from torch.nn import functional

from scripts.train_dpo import compute_dpo_loss
from slm.configuration import DpoConfiguration, LanguageModelConfiguration
from slm.transformer import SmallLanguageModel


def test_chunked_sequence_logps_match_full_logits() -> None:
    torch.manual_seed(0)
    full_cfg = LanguageModelConfiguration(
        vocabulary_size=128,
        hidden_size=32,
        feed_forward_size=64,
        number_of_layers=2,
        number_of_query_heads=2,
        number_of_key_value_heads=1,
        maximum_sequence_length=32,
        loss_chunk_size=0,
    )
    model_full = SmallLanguageModel(full_cfg).eval()

    chunked_cfg = LanguageModelConfiguration(**{**full_cfg.__dict__, "loss_chunk_size": 5})
    model_chunked = SmallLanguageModel(chunked_cfg).eval()
    model_chunked.load_state_dict(model_full.state_dict())

    input_ids = torch.randint(0, 128, (2, 14))
    target_ids = input_ids.clone()
    target_ids[:, :5] = -100
    target_ids[1, 11:] = -100

    logits = model_full(input_ids, target_token_ids=target_ids)["logits"]
    log_probs = functional.log_softmax(logits[:, :-1, :].float(), dim=-1)
    shifted_targets = target_ids[:, 1:]
    valid_mask = shifted_targets != -100
    safe_targets = shifted_targets.clamp(min=0)
    gathered = log_probs.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    expected_logps = (gathered * valid_mask).sum(dim=1)

    actual_logps = model_chunked.compute_sequence_log_probabilities(input_ids, target_ids)
    assert torch.allclose(actual_logps, expected_logps, atol=1e-4)


def test_dpo_loss_identity_and_gradient_step() -> None:
    ref_chosen = torch.tensor([-10.0, -12.0])
    ref_rejected = torch.tensor([-11.0, -13.0])

    loss_equal, acc_equal, margin_equal = compute_dpo_loss(
        ref_chosen, ref_rejected, ref_chosen, ref_rejected, beta=0.2
    )
    assert math.isclose(loss_equal.item(), math.log(2.0), rel_tol=1e-5)
    assert acc_equal.item() == 0.0
    assert math.isclose(margin_equal.item(), 0.0, abs_tol=1e-6)

    cfg = LanguageModelConfiguration(
        vocabulary_size=128,
        hidden_size=32,
        feed_forward_size=64,
        number_of_layers=2,
        number_of_query_heads=2,
        number_of_key_value_heads=1,
        maximum_sequence_length=32,
        loss_chunk_size=8,
    )
    model = SmallLanguageModel(cfg)
    chosen_in = torch.randint(0, 128, (2, 12))
    rejected_in = torch.randint(0, 128, (2, 12))
    chosen_tgt = chosen_in.clone()
    chosen_tgt[:, :4] = -100
    rejected_tgt = rejected_in.clone()
    rejected_tgt[:, :4] = -100

    pol_c = model.compute_sequence_log_probabilities(chosen_in, chosen_tgt)
    pol_r = model.compute_sequence_log_probabilities(rejected_in, rejected_tgt)
    loss, _, _ = compute_dpo_loss(pol_c, pol_r, pol_c.detach(), pol_r.detach(), beta=0.2)
    loss.backward()


def test_dpo_configs_load() -> None:
    cfg_135 = DpoConfiguration.from_yaml("configs/dpo_135m_ultrafeedback.yaml")
    assert cfg_135.beta == 0.2
    cfg_857 = DpoConfiguration.from_yaml("configs/dpo_857m_ultrafeedback.yaml")
    assert cfg_857.use_gradient_checkpointing is True
