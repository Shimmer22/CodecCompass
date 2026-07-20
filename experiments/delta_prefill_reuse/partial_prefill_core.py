"""Layer-wise partial prefill for Qwen2.5-VL visual-token cache reuse."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import torch
import torch.nn.functional as F
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb


@dataclass
class PrefillCache:
    """The active one-frame cache needed by the next partial prefill."""

    visual_hidden_inputs: torch.Tensor
    layers: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    image_positions: torch.Tensor
    first_log_probs: torch.Tensor
    latency_ms: float

    @property
    def visual_tokens(self) -> int:
        return int(self.image_positions.numel())

    def active_bytes(self) -> int:
        tensors = [self.visual_hidden_inputs]
        tensors.extend(item for layer in self.layers for item in layer)
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def topk_mask(scores: torch.Tensor, ratio: float) -> torch.Tensor:
    """Select exactly ceil(ratio * tokens), with zero and one as useful endpoints."""

    if scores.ndim != 1:
        raise ValueError(f"scores must be rank one, got {tuple(scores.shape)}")
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"ratio must be in [0, 1], got {ratio}")
    count = int(torch.ceil(torch.tensor(scores.numel() * ratio)).item())
    mask = torch.zeros(scores.numel(), dtype=torch.bool, device=scores.device)
    if count:
        indices = torch.topk(scores.float(), count, largest=True, sorted=False).indices
        mask[indices] = True
    return mask


def active_positions(image_positions: torch.Tensor, refresh_mask: torch.Tensor, sequence_length: int) -> torch.Tensor:
    """Return sorted prompt positions for all text tokens and refreshed visual tokens."""

    if refresh_mask.shape != image_positions.shape:
        raise ValueError(f"refresh/image shape mismatch: {refresh_mask.shape} vs {image_positions.shape}")
    active = torch.ones(sequence_length, dtype=torch.bool, device=image_positions.device)
    active[image_positions] = refresh_mask
    return torch.nonzero(active, as_tuple=False).flatten()


def causal_mask_for_positions(
    query_positions: torch.Tensor,
    sequence_length: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build an additive causal mask for non-contiguous queries in original prompt order."""

    keys = torch.arange(sequence_length, device=query_positions.device)
    allowed = keys[None, :] <= query_positions[:, None]
    mask = torch.zeros(allowed.shape, dtype=dtype, device=query_positions.device)
    mask.masked_fill_(~allowed, torch.finfo(dtype).min)
    return mask[None, None, :, :]


def _cache_layers(past_key_values) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    if hasattr(past_key_values, "to_legacy_cache"):
        return tuple(past_key_values.to_legacy_cache())
    if isinstance(past_key_values, (tuple, list)):
        return tuple(past_key_values)
    if hasattr(past_key_values, "layers"):
        return tuple((layer.keys, layer.values) for layer in past_key_values.layers)
    raise TypeError(f"Unsupported cache type: {type(past_key_values)!r}")


@torch.inference_mode()
def capture_full_prefill(
    model,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    image_positions: torch.Tensor,
) -> PrefillCache:
    """Run native full prefill and retain only the hidden states required for visual reuse."""

    begin = perf_counter()
    output = model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=True,
        output_hidden_states=True,
        return_dict=True,
    )
    latency_ms = (perf_counter() - begin) * 1000
    layers = _cache_layers(output.past_key_values)
    visual_hidden = torch.stack(
        [hidden[0].index_select(0, image_positions) for hidden in output.hidden_states[:-1]]
    )
    logits = F.linear(output.last_hidden_state[:, -1].float(), model.embed_tokens.weight.float())[0]
    return PrefillCache(
        visual_hidden_inputs=visual_hidden,
        layers=layers,
        image_positions=image_positions,
        first_log_probs=logits.log_softmax(dim=-1),
        latency_ms=latency_ms,
    )


@torch.inference_mode()
def partial_prefill(
    model,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    previous: PrefillCache,
    refresh_mask: torch.Tensor,
) -> PrefillCache:
    """Recompute selected visual queries and all text queries against a mixed full K/V grid."""

    if inputs_embeds.shape[0] != 1:
        raise ValueError("The correctness prototype supports batch size one")
    if len(model.layers) != previous.visual_hidden_inputs.shape[0]:
        raise ValueError("Layer count differs from the previous cache")
    image_positions = previous.image_positions.to(inputs_embeds.device)
    refresh_mask = refresh_mask.to(device=inputs_embeds.device, dtype=torch.bool)
    sequence_length = int(inputs_embeds.shape[1])
    query_positions = active_positions(image_positions, refresh_mask, sequence_length)
    query_hidden = inputs_embeds.index_select(1, query_positions)
    selected_visual = torch.nonzero(refresh_mask, as_tuple=False).flatten()
    selected_prompt_positions = image_positions.index_select(0, selected_visual)
    selected_query_offsets = torch.searchsorted(query_positions, selected_prompt_positions)
    position_embeddings = model.rotary_emb(inputs_embeds, position_ids)
    cos, sin = (item.index_select(2, query_positions) for item in position_embeddings)
    attention_mask = causal_mask_for_positions(query_positions, sequence_length, inputs_embeds.dtype)
    visual_hidden_inputs = []
    mixed_layers = []

    begin = perf_counter()
    for layer_index, layer in enumerate(model.layers):
        previous_visual = previous.visual_hidden_inputs[layer_index].to(inputs_embeds.device)
        mixed_visual = previous_visual.clone()
        if selected_visual.numel():
            mixed_visual.index_copy_(0, selected_visual, query_hidden[0].index_select(0, selected_query_offsets))
        visual_hidden_inputs.append(mixed_visual)

        residual = query_hidden
        normalized = layer.input_layernorm(query_hidden)
        attention = layer.self_attn
        query = attention.q_proj(normalized)
        key = attention.k_proj(normalized)
        value = attention.v_proj(normalized)
        query = query.view(1, query.shape[1], attention.num_heads, attention.head_dim).transpose(1, 2)
        key = key.view(1, key.shape[1], attention.num_key_value_heads, attention.head_dim).transpose(1, 2)
        value = value.view(1, value.shape[1], attention.num_key_value_heads, attention.head_dim).transpose(1, 2)
        query, key = apply_multimodal_rotary_pos_emb(
            query,
            key,
            cos,
            sin,
            attention.rope_scaling["mrope_section"],
        )

        previous_key, previous_value = previous.layers[layer_index]
        mixed_key = previous_key.to(inputs_embeds.device).clone()
        mixed_value = previous_value.to(inputs_embeds.device).clone()
        mixed_key.index_copy_(2, query_positions, key)
        mixed_value.index_copy_(2, query_positions, value)
        mixed_layers.append((mixed_key, mixed_value))

        attention_output, _ = sdpa_attention_forward(
            attention,
            query,
            mixed_key,
            mixed_value,
            attention_mask,
            dropout=0.0,
            scaling=attention.scaling,
            is_causal=False,
        )
        attention_output = attention_output.reshape(1, query_hidden.shape[1], -1).contiguous()
        query_hidden = residual + attention.o_proj(attention_output)
        residual = query_hidden
        query_hidden = residual + layer.mlp(layer.post_attention_layernorm(query_hidden))

    latency_ms = (perf_counter() - begin) * 1000
    final_hidden = model.norm(query_hidden)
    last_offset = int(torch.searchsorted(query_positions, torch.tensor(sequence_length - 1, device=query_positions.device)))
    logits = F.linear(final_hidden[:, last_offset].float(), model.embed_tokens.weight.float())[0]
    return PrefillCache(
        visual_hidden_inputs=torch.stack(visual_hidden_inputs),
        layers=tuple(mixed_layers),
        image_positions=image_positions,
        first_log_probs=logits.log_softmax(dim=-1),
        latency_ms=latency_ms,
    )
