"""Scalable PyTorch Transformer language model with human-readable naming."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional
from torch.utils.checkpoint import checkpoint

from slm.configuration import LanguageModelConfiguration


class RootMeanSquareNorm(nn.Module):
    """Root Mean Square Layer Normalization computed in float32 for numerical stability."""

    def __init__(self, hidden_size: int, epsilon: float = 1e-5) -> None:
        super().__init__()
        self.scale_weight = nn.Parameter(torch.ones(hidden_size))
        self.epsilon = epsilon

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        original_dtype = hidden_states.dtype
        float_states = hidden_states.float()
        mean_square = float_states.pow(2).mean(dim=-1, keepdim=True)
        normalized_states = float_states * torch.rsqrt(mean_square + self.epsilon)
        return (self.scale_weight * normalized_states).to(original_dtype)


def precompute_rotary_embeddings(
    head_dimension: int,
    maximum_sequence_length: int,
    base_frequency: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine lookup tables for Rotary Position Embeddings (RoPE)."""
    channel_indices = torch.arange(0, head_dimension, 2, device=device).float()
    inverse_frequencies = 1.0 / (base_frequency ** (channel_indices / head_dimension))
    token_positions = torch.arange(maximum_sequence_length, device=device).float()
    angles = torch.outer(token_positions, inverse_frequencies)
    doubled_angles = torch.cat((angles, angles), dim=-1)
    return doubled_angles.cos(), doubled_angles.sin()


def _rotate_half_channels(tensor: torch.Tensor) -> torch.Tensor:
    half_dimension = tensor.shape[-1] // 2
    first_half = tensor[..., :half_dimension]
    second_half = tensor[..., half_dimension:]
    return torch.cat((-second_half, first_half), dim=-1)


def apply_rotary_position_embeddings(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    cosine_table: torch.Tensor,
    sine_table: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query and key tensors shaped (batch, heads, seq, dim)."""
    broadcast_cos = cosine_table.unsqueeze(0).unsqueeze(0).to(dtype=query_states.dtype)
    broadcast_sin = sine_table.unsqueeze(0).unsqueeze(0).to(dtype=query_states.dtype)
    rotated_queries = (query_states * broadcast_cos) + (
        _rotate_half_channels(query_states) * broadcast_sin
    )
    rotated_keys = (key_states * broadcast_cos) + (
        _rotate_half_channels(key_states) * broadcast_sin
    )
    return rotated_queries, rotated_keys


class GroupedQueryAttention(nn.Module):
    """Causal Grouped-Query Attention using PyTorch scaled_dot_product_attention."""

    def __init__(self, configuration: LanguageModelConfiguration) -> None:
        super().__init__()
        self.number_of_query_heads = configuration.number_of_query_heads
        self.number_of_key_value_heads = configuration.number_of_key_value_heads
        self.queries_per_key_value_group = configuration.queries_per_key_value_group
        self.head_dimension = configuration.attention_head_dimension
        self.dropout_probability = configuration.dropout_probability

        query_output_size = self.number_of_query_heads * self.head_dimension
        key_value_output_size = self.number_of_key_value_heads * self.head_dimension

        self.query_projection = nn.Linear(configuration.hidden_size, query_output_size, bias=False)
        self.key_projection = nn.Linear(
            configuration.hidden_size, key_value_output_size, bias=False
        )
        self.value_projection = nn.Linear(
            configuration.hidden_size, key_value_output_size, bias=False
        )
        self.output_projection = nn.Linear(query_output_size, configuration.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cosine_table: torch.Tensor,
        sine_table: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch_size, sequence_length, _ = hidden_states.shape

        queries = (
            self.query_projection(hidden_states)
            .view(batch_size, sequence_length, self.number_of_query_heads, self.head_dimension)
            .transpose(1, 2)
        )
        keys = (
            self.key_projection(hidden_states)
            .view(batch_size, sequence_length, self.number_of_key_value_heads, self.head_dimension)
            .transpose(1, 2)
        )
        values = (
            self.value_projection(hidden_states)
            .view(batch_size, sequence_length, self.number_of_key_value_heads, self.head_dimension)
            .transpose(1, 2)
        )

        queries, keys = apply_rotary_position_embeddings(queries, keys, cosine_table, sine_table)

        if past_key_value is not None:
            previous_keys, previous_values = past_key_value
            keys = torch.cat((previous_keys, keys), dim=2)
            values = torch.cat((previous_values, values), dim=2)
        present_key_value = (keys, values)

        if self.queries_per_key_value_group > 1:
            expanded_keys = keys.repeat_interleave(self.queries_per_key_value_group, dim=1)
            expanded_values = values.repeat_interleave(self.queries_per_key_value_group, dim=1)
        else:
            expanded_keys, expanded_values = keys, values

        use_causal_mask = past_key_value is None and sequence_length > 1
        attention_output = functional.scaled_dot_product_attention(
            queries,
            expanded_keys,
            expanded_values,
            dropout_p=self.dropout_probability if self.training else 0.0,
            is_causal=use_causal_mask,
        )
        merged_heads = (
            attention_output.transpose(1, 2)
            .contiguous()
            .view(batch_size, sequence_length, self.number_of_query_heads * self.head_dimension)
        )
        return self.output_projection(merged_heads), present_key_value


class SwiGLUFeedForward(nn.Module):
    """SwiGLU gated feed-forward network."""

    def __init__(self, configuration: LanguageModelConfiguration) -> None:
        super().__init__()
        self.gate_projection = nn.Linear(
            configuration.hidden_size, configuration.feed_forward_size, bias=False
        )
        self.up_projection = nn.Linear(
            configuration.hidden_size, configuration.feed_forward_size, bias=False
        )
        self.down_projection = nn.Linear(
            configuration.feed_forward_size, configuration.hidden_size, bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gated_activations = functional.silu(self.gate_projection(hidden_states))
        return self.down_projection(gated_activations * self.up_projection(hidden_states))


class TransformerDecoderBlock(nn.Module):
    """Pre-norm decoder block combining Grouped-Query Attention and SwiGLU."""

    def __init__(self, configuration: LanguageModelConfiguration) -> None:
        super().__init__()
        self.attention_norm = RootMeanSquareNorm(
            configuration.hidden_size, epsilon=configuration.rms_norm_epsilon
        )
        self.self_attention = GroupedQueryAttention(configuration)
        self.feed_forward_norm = RootMeanSquareNorm(
            configuration.hidden_size, epsilon=configuration.rms_norm_epsilon
        )
        self.feed_forward = SwiGLUFeedForward(configuration)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cosine_table: torch.Tensor,
        sine_table: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attention_output, present_key_value = self.self_attention(
            self.attention_norm(hidden_states),
            cosine_table,
            sine_table,
            past_key_value=past_key_value,
        )
        hidden_states = hidden_states + attention_output
        hidden_states = hidden_states + self.feed_forward(self.feed_forward_norm(hidden_states))
        return hidden_states, present_key_value


def _chunk_cross_entropy_step(
    hidden_chunk: torch.Tensor,
    target_chunk: torch.Tensor,
    head_weight: torch.Tensor,
) -> torch.Tensor:
    chunk_logits = functional.linear(hidden_chunk, head_weight)
    return functional.cross_entropy(
        chunk_logits.float(),
        target_chunk,
        ignore_index=-100,
        reduction="sum",
    )


def _chunk_per_token_log_probs_step(
    hidden_chunk: torch.Tensor,
    target_chunk: torch.Tensor,
    head_weight: torch.Tensor,
) -> torch.Tensor:
    """Compute per-token log-probabilities for shape (batch, chunk) with -100 masked to 0."""
    batch_size, chunk_len, _ = hidden_chunk.shape
    chunk_logits = functional.linear(hidden_chunk, head_weight)
    nll = functional.cross_entropy(
        chunk_logits.float().reshape(-1, chunk_logits.size(-1)),
        target_chunk.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape(batch_size, chunk_len)
    return -nll


class SmallLanguageModel(nn.Module):
    """Scalable decoder-only Transformer supporting 135M to 857M+ parameters on 12 GB VRAM."""

    def __init__(self, configuration: LanguageModelConfiguration) -> None:
        super().__init__()
        self.configuration = configuration
        self.use_gradient_checkpointing = False

        self.token_embedding = nn.Embedding(
            configuration.vocabulary_size, configuration.hidden_size
        )
        self.decoder_blocks = nn.ModuleList(
            [TransformerDecoderBlock(configuration) for _ in range(configuration.number_of_layers)]
        )
        self.final_norm = RootMeanSquareNorm(
            configuration.hidden_size, epsilon=configuration.rms_norm_epsilon
        )
        self.language_model_head = nn.Linear(
            configuration.hidden_size, configuration.vocabulary_size, bias=False
        )

        if configuration.tie_embedding_weights:
            self.language_model_head.weight = self.token_embedding.weight

        cosine_table, sine_table = precompute_rotary_embeddings(
            configuration.attention_head_dimension,
            configuration.maximum_sequence_length,
            base_frequency=configuration.rope_base_frequency,
        )
        self.register_buffer("rotary_cosine_table", cosine_table, persistent=False)
        self.register_buffer("rotary_sine_table", sine_table, persistent=False)

        self.apply(self._initialize_weights)
        residual_std = 0.02 / math.sqrt(2 * configuration.number_of_layers)
        for block in self.decoder_blocks:
            nn.init.normal_(block.self_attention.output_projection.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.feed_forward.down_projection.weight, mean=0.0, std=residual_std)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def enable_gradient_checkpointing(self) -> None:
        self.use_gradient_checkpointing = True

    def count_parameters(self, unique_only: bool = True) -> int:
        if not unique_only:
            return sum(parameter.numel() for parameter in self.parameters())
        seen_parameter_ids: set[int] = set()
        total_parameters = 0
        for parameter in self.parameters():
            parameter_id = id(parameter)
            if parameter_id not in seen_parameter_ids:
                seen_parameter_ids.add(parameter_id)
                total_parameters += parameter.numel()
        return total_parameters

    def _compute_chunked_loss(
        self,
        hidden_states: torch.Tensor,
        target_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        shifted_states = hidden_states[:, :-1, :].contiguous().view(-1, self.configuration.hidden_size)
        shifted_targets = target_token_ids[:, 1:].contiguous().view(-1)

        valid_token_count = (shifted_targets != -100).sum().clamp(min=1)
        chunk_size = self.configuration.loss_chunk_size

        total_loss = shifted_states.new_zeros((), dtype=torch.float32)
        for start_index in range(0, shifted_states.size(0), chunk_size):
            end_index = start_index + chunk_size
            hidden_chunk = shifted_states[start_index:end_index]
            target_chunk = shifted_targets[start_index:end_index]
            if self.training:
                chunk_loss = checkpoint(
                    _chunk_cross_entropy_step,
                    hidden_chunk,
                    target_chunk,
                    self.language_model_head.weight,
                    use_reentrant=False,
                )
            else:
                chunk_loss = _chunk_cross_entropy_step(
                    hidden_chunk, target_chunk, self.language_model_head.weight
                )
            total_loss = total_loss + chunk_loss

        return total_loss / valid_token_count

    def forward(
        self,
        input_token_ids: torch.Tensor,
        target_token_ids: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> dict[str, object]:
        _, sequence_length = input_token_ids.shape
        past_sequence_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0
        end_position = past_sequence_length + sequence_length
        if end_position > self.configuration.maximum_sequence_length:
            raise ValueError(
                f"Total sequence length ({end_position}) exceeds maximum_sequence_length "
                f"({self.configuration.maximum_sequence_length})."
            )

        cosine_slice = self.rotary_cosine_table[past_sequence_length:end_position]
        sine_slice = self.rotary_sine_table[past_sequence_length:end_position]
        hidden_states = self.token_embedding(input_token_ids)

        next_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if use_cache else None
        for layer_index, block in enumerate(self.decoder_blocks):
            layer_cache = past_key_values[layer_index] if past_key_values is not None else None
            if self.training and self.use_gradient_checkpointing and not use_cache:
                hidden_states, present_key_value = checkpoint(
                    block, hidden_states, cosine_slice, sine_slice, None, use_reentrant=False
                )
            else:
                hidden_states, present_key_value = block(
                    hidden_states, cosine_slice, sine_slice, past_key_value=layer_cache
                )
            if next_key_values is not None:
                next_key_values.append(present_key_value)

        hidden_states = self.final_norm(hidden_states)

        if target_token_ids is not None:
            if self.configuration.loss_chunk_size > 0:
                loss = self._compute_chunked_loss(hidden_states, target_token_ids)
                return {"logits": None, "loss": loss, "past_key_values": next_key_values}
            logits = self.language_model_head(hidden_states)
            shifted_logits = logits[:, :-1, :].contiguous()
            shifted_targets = target_token_ids[:, 1:].contiguous()
            loss = functional.cross_entropy(
                shifted_logits.float().view(-1, self.configuration.vocabulary_size),
                shifted_targets.view(-1),
                ignore_index=-100,
            )
            return {"logits": logits, "loss": loss, "past_key_values": next_key_values}

        logits = self.language_model_head(hidden_states[:, [-1], :])
        return {"logits": logits, "loss": None, "past_key_values": next_key_values}

    def compute_sequence_log_probabilities(
        self,
        input_token_ids: torch.Tensor,
        target_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute summed log-probabilities per sequence over non-(-100) target tokens."""
        _, sequence_length = input_token_ids.shape
        if sequence_length > self.configuration.maximum_sequence_length:
            raise ValueError(
                f"Sequence length ({sequence_length}) exceeds maximum_sequence_length "
                f"({self.configuration.maximum_sequence_length})."
            )
        cosine_slice = self.rotary_cosine_table[:sequence_length]
        sine_slice = self.rotary_sine_table[:sequence_length]
        hidden_states = self.token_embedding(input_token_ids)

        for block in self.decoder_blocks:
            if self.training and self.use_gradient_checkpointing:
                hidden_states, _ = checkpoint(
                    block, hidden_states, cosine_slice, sine_slice, None, use_reentrant=False
                )
            else:
                hidden_states, _ = block(hidden_states, cosine_slice, sine_slice)

        hidden_states = self.final_norm(hidden_states)
        shifted_states = hidden_states[:, :-1, :].contiguous()
        shifted_targets = target_token_ids[:, 1:].contiguous()

        chunk_size = self.configuration.loss_chunk_size
        if chunk_size <= 0:
            chunk_size = shifted_states.size(1)

        sequence_logps = shifted_states.new_zeros((shifted_states.size(0),), dtype=torch.float32)
        for start in range(0, shifted_states.size(1), chunk_size):
            end = start + chunk_size
            hidden_chunk = shifted_states[:, start:end, :]
            target_chunk = shifted_targets[:, start:end]
            if self.training:
                chunk_logps = checkpoint(
                    _chunk_per_token_log_probs_step,
                    hidden_chunk,
                    target_chunk,
                    self.language_model_head.weight,
                    use_reentrant=False,
                )
            else:
                chunk_logps = _chunk_per_token_log_probs_step(
                    hidden_chunk, target_chunk, self.language_model_head.weight
                )
            sequence_logps = sequence_logps + chunk_logps.sum(dim=1)
        return sequence_logps

    @torch.inference_mode()
    def generate(
        self,
        prompt_token_ids: torch.Tensor,
        maximum_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 40,
        end_of_sequence_token_id: int | None = None,
        repetition_penalty: float = 1.0,
    ) -> torch.Tensor:
        """Autoregressively sample new tokens using KV caching."""
        self.eval()
        generated_sequence = prompt_token_ids
        past_key_values = None
        current_tokens = prompt_token_ids

        for _ in range(maximum_new_tokens):
            if generated_sequence.shape[1] >= self.configuration.maximum_sequence_length:
                break
            outputs = self(current_tokens, past_key_values=past_key_values, use_cache=True)
            past_key_values = outputs["past_key_values"]
            next_token_logits = outputs["logits"][:, -1, :].float()

            if repetition_penalty != 1.0:
                for batch_idx in range(generated_sequence.size(0)):
                    seen_tokens = torch.unique(generated_sequence[batch_idx])
                    token_logits = next_token_logits[batch_idx, seen_tokens]
                    penalized = torch.where(
                        token_logits < 0,
                        token_logits * repetition_penalty,
                        token_logits / repetition_penalty,
                    )
                    next_token_logits[batch_idx, seen_tokens] = penalized

            if temperature <= 0.0:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            else:
                scaled_logits = next_token_logits / temperature
                if top_k > 0:
                    top_values, _ = torch.topk(scaled_logits, min(top_k, scaled_logits.size(-1)))
                    threshold = top_values[:, [-1]]
                    scaled_logits = scaled_logits.masked_fill(scaled_logits < threshold, float("-inf"))
                probabilities = functional.softmax(scaled_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)

            generated_sequence = torch.cat((generated_sequence, next_token), dim=1)
            current_tokens = next_token

            if (
                end_of_sequence_token_id is not None
                and (next_token == end_of_sequence_token_id).all()
            ):
                break

        return generated_sequence
