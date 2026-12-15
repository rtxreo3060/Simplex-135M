"""Configuration dataclasses and YAML loaders for Simplex-135M."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class SimplexConfig:
    """Architecture hyperparameters for the Simplex-135M Transformer."""

    vocab_size: int = 49152
    hidden_size: int = 576
    intermediate_size: int = 1536
    num_hidden_layers: int = 30
    num_attention_heads: int = 9
    num_key_value_heads: int = 3
    max_position_embeddings: int = 2048
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})."
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SimplexConfig":
        data = _load_yaml(path)
        return cls(**data)


@dataclass
class PretrainConfig:
    """Training hyperparameters tuned for single-GPU (RTX 3060 12GB) pre-training."""

    model_config: str = "configs/model_135m.yaml"
    data_dir: str = "data/pretrain"
    output_dir: str = "checkpoints/pretrain"
    seq_len: int = 1024
    micro_batch_size: int = 4
    gradient_accumulation_steps: int = 64
    max_steps: int = 10000
    learning_rate: float = 6e-4
    min_learning_rate: float = 6e-5
    warmup_steps: int = 500
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    dtype: str = "bfloat16"
    gradient_checkpointing: bool = True
    compile_model: bool = False
    log_interval: int = 10
    eval_interval: int = 250
    save_interval: int = 1000
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PretrainConfig":
        data = _load_yaml(path)
        return cls(**data)


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping in YAML file {path}, got {type(loaded).__name__}.")
    return loaded
