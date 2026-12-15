"""Human-readable configuration dataclasses and YAML loaders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class LanguageModelConfiguration:
    """Architecture hyperparameters for a scalable decoder-only language model."""

    vocabulary_size: int = 50304
    hidden_size: int = 1536
    feed_forward_size: int = 4096
    number_of_layers: int = 28
    number_of_query_heads: int = 24
    number_of_key_value_heads: int = 4
    maximum_sequence_length: int = 2048
    rms_norm_epsilon: float = 1e-5
    rope_base_frequency: float = 10000.0
    tie_embedding_weights: bool = True
    dropout_probability: float = 0.0
    loss_chunk_size: int = 256

    def __post_init__(self) -> None:
        if self.hidden_size % self.number_of_query_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"number_of_query_heads ({self.number_of_query_heads})."
            )
        if self.number_of_query_heads % self.number_of_key_value_heads != 0:
            raise ValueError(
                f"number_of_query_heads ({self.number_of_query_heads}) must be divisible by "
                f"number_of_key_value_heads ({self.number_of_key_value_heads})."
            )

    @property
    def attention_head_dimension(self) -> int:
        return self.hidden_size // self.number_of_query_heads

    @property
    def queries_per_key_value_group(self) -> int:
        return self.number_of_query_heads // self.number_of_key_value_heads

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> LanguageModelConfiguration:
        return cls(**_read_yaml_mapping(yaml_path))


@dataclass
class PretrainingConfiguration:
    """Training hyperparameters tuned for single-GPU pre-training."""

    architecture_config_path: str = "configs/architecture_760m.yaml"
    dataset_directory: str = "data/pretraining"
    checkpoint_directory: str = "checkpoints/pretraining_760m"
    sequence_length: int = 1024
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 128
    maximum_steps: int = 20000
    learning_rate: float = 3e-4
    minimum_learning_rate: float = 3e-5
    warmup_steps: int = 1000
    weight_decay: float = 0.1
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    gradient_clip_norm: float = 1.0
    optimizer_type: str = "adamw_8bit"
    model_precision: str = "bfloat16"
    use_gradient_checkpointing: bool = True
    logging_interval: int = 10
    evaluation_interval: int = 250
    evaluation_batches: int = 20
    checkpoint_interval: int = 500
    random_seed: int = 42
    use_tensorboard: bool = True
    use_wandb: bool = False
    wandb_project_name: str = "simplex-slm"

    def __post_init__(self) -> None:
        if self.learning_rate <= self.minimum_learning_rate:
            raise ValueError(
                f"learning_rate ({self.learning_rate}) must be greater than "
                f"minimum_learning_rate ({self.minimum_learning_rate})."
            )

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> PretrainingConfiguration:
        return cls(**_read_yaml_mapping(yaml_path))


def _read_yaml_mapping(yaml_path: str | Path) -> dict[str, Any]:
    with Path(yaml_path).open("r", encoding="utf-8") as file_handle:
        parsed = yaml.safe_load(file_handle) or {}
    if not isinstance(parsed, dict):
        raise TypeError(f"Expected a YAML dictionary in {yaml_path}, got {type(parsed).__name__}.")
    return parsed
