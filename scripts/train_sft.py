"""Supervised Fine-Tuning (SFT) script for Simplex-135M on chat/instruction datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from simplex.config import SimplexConfig
from simplex.model import SimplexForCausalLM
from simplex.tokenizer import load_tokenizer


class ChatSFTDataset(Dataset):
    """Formats multi-turn message lists into token sequences for causal SFT."""

    def __init__(self, rows: list[dict], tokenizer, seq_len: int) -> None:
        self.samples: list[torch.Tensor] = []
        eos_id = tokenizer.eos_token_id
        for row in rows:
            messages = row.get("messages") or []
            if not messages:
                continue
            formatted = "\n".join(
                f"<|{m.get('role', 'user')}|>\n{m.get('content', '')}" for m in messages
            )
            ids = tokenizer.encode(formatted, truncation=True, max_length=seq_len - 1) + [eos_id]
            if len(ids) >= 4:
                self.samples.append(torch.tensor(ids, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.samples[idx]


def collate_pad(batch: list[torch.Tensor], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(item.size(0) for item in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, item in enumerate(batch):
        input_ids[i, : item.size(0)] = item
        labels[i, : item.size(0)] = item
    return input_ids, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SFT on a pretrained Simplex-135M checkpoint.")
    parser.add_argument("--config", type=Path, default=Path("configs/sft.yaml"))
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = SimplexConfig.from_yaml(cfg["model_config"])
    model = SimplexForCausalLM(model_cfg).to(device)

    ckpt_path = Path(cfg["base_checkpoint"])
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        print(f"Warning: {ckpt_path} not found; starting SFT from randomly initialized weights.")

    if cfg.get("gradient_checkpointing", True):
        model.enable_gradient_checkpointing()

    tokenizer = load_tokenizer()
    raw_ds = load_dataset(
        cfg["dataset_name"],
        name=cfg.get("dataset_config"),
        split=cfg["dataset_split"],
    )
    dataset = ChatSFTDataset(list(raw_ds), tokenizer, seq_len=cfg["seq_len"])
    loader = DataLoader(
        dataset,
        batch_size=cfg["micro_batch_size"],
        shuffle=True,
        collate_fn=lambda b: collate_pad(b, tokenizer.pad_token_id),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    amp_dtype = getattr(torch, cfg.get("dtype", "bfloat16"))
    use_amp = device.type == "cuda"

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    for epoch in range(cfg["epochs"]):
        optimizer.zero_grad(set_to_none=True)
        for step, (input_ids, labels) in enumerate(tqdm(loader, desc=f"SFT Epoch {epoch + 1}")):
            input_ids, labels = input_ids.to(device), labels.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(input_ids, labels=labels)
                loss = out["loss"] / cfg["gradient_accumulation_steps"]
            loss.backward()

            if (step + 1) % cfg["gradient_accumulation_steps"] == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        torch.save(
            {"model_state_dict": model.state_dict(), "model_config": model_cfg.__dict__},
            out_dir / "latest.pt",
        )
    print(f"SFT finished. Saved checkpoint to {out_dir / 'latest.pt'}")


if __name__ == "__main__":
    main()
