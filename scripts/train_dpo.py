"""Direct Preference Optimization (DPO) alignment script for Simplex-135M."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from datasets import load_dataset
from tqdm import tqdm

from simplex.config import SimplexConfig
from simplex.model import SimplexForCausalLM
from simplex.tokenizer import load_tokenizer


def sequence_logprobs(model: SimplexForCausalLM, input_ids: torch.Tensor) -> torch.Tensor:
    logits = model(input_ids)["logits"]
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_lp = torch.gather(log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
    return token_lp.sum(dim=-1)


def dpo_loss(
    policy_chosen_lp: torch.Tensor,
    policy_rejected_lp: torch.Tensor,
    ref_chosen_lp: torch.Tensor,
    ref_rejected_lp: torch.Tensor,
    beta: float = 0.5,
) -> torch.Tensor:
    pi_logratios = policy_chosen_lp - policy_rejected_lp
    ref_logratios = ref_chosen_lp - ref_rejected_lp
    return -F.logsigmoid(beta * (pi_logratios - ref_logratios)).mean()


def format_dialogue(value: object) -> str:
    """Convert HuggingFace chat message lists or plain strings into prompt text."""
    if isinstance(value, list):
        return "\n".join(
            f"<|{m.get('role', 'user')}|>\n{m.get('content', '')}"
            for m in value
            if isinstance(m, dict)
        )
    return str(value or "")


def main() -> None:
    parser = argparse.ArgumentParser(description="Align Simplex-135M with Direct Preference Optimization.")
    parser.add_argument("--config", type=Path, default=Path("configs/dpo.yaml"))
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = SimplexConfig.from_yaml(cfg["model_config"])
    policy = SimplexForCausalLM(model_cfg).to(device)

    ckpt_path = Path(cfg["sft_checkpoint"])
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        policy.load_state_dict(ckpt["model_state_dict"])
    else:
        print(f"Warning: {ckpt_path} not found; initializing policy randomly.")

    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    if cfg.get("gradient_checkpointing", True):
        policy.enable_gradient_checkpointing()

    tokenizer = load_tokenizer()
    ds = load_dataset(
        cfg["dataset_name"],
        name=cfg.get("dataset_config"),
        split=cfg["dataset_split"],
    )
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg["learning_rate"])

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    amp_dtype = getattr(torch, cfg.get("dtype", "bfloat16"))
    use_amp = device.type == "cuda"

    policy.train()
    optimizer.zero_grad(set_to_none=True)
    for step, row in enumerate(tqdm(ds, desc="DPO Alignment")):
        chosen_text = format_dialogue(row.get("chosen"))
        rejected_text = format_dialogue(row.get("rejected"))
        if not chosen_text or not rejected_text:
            continue

        chosen_ids = tokenizer.encode(
            chosen_text, return_tensors="pt", truncation=True, max_length=cfg["seq_len"]
        ).to(device)
        rejected_ids = tokenizer.encode(
            rejected_text, return_tensors="pt", truncation=True, max_length=cfg["seq_len"]
        ).to(device)

        with torch.no_grad():
            ref_c = sequence_logprobs(ref_model, chosen_ids)
            ref_r = sequence_logprobs(ref_model, rejected_ids)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            pol_c = sequence_logprobs(policy, chosen_ids)
            pol_r = sequence_logprobs(policy, rejected_ids)
            loss = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=cfg["beta"])
            loss = loss / cfg["gradient_accumulation_steps"]
        loss.backward()

        if (step + 1) % cfg["gradient_accumulation_steps"] == 0:
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    torch.save(
        {"model_state_dict": policy.state_dict(), "model_config": model_cfg.__dict__},
        out_dir / "latest.pt",
    )
    print(f"DPO finished. Saved checkpoint to {out_dir / 'latest.pt'}")


if __name__ == "__main__":
    main()
