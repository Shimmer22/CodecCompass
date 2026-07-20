"""Multi-frame prompt, partial-prefill, KV-storage, and decoding helpers."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLModel,
    apply_multimodal_rotary_pos_emb,
)


@dataclass
class MultiFramePrefill:
    layers: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    image_positions: torch.Tensor
    frame_positions: tuple[torch.Tensor, ...]
    first_log_probs: torch.Tensor
    latency_ms: float
    active_ratio: float


class RopeShim:
    def __init__(self, config):
        self.config = config


def make_prompt_inputs(processor, images, sample, model_config, min_pixels: int, max_pixels: int):
    options = "\n".join(sample["options"])
    question = (
        f"These are {len(images)} frames sampled in chronological order from one video.\n"
        f"Question: {sample['question']}\n{options}\n"
        "Respond with only the letter of the best option (A, B, C, or D)."
    )
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": question})
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = processor(
        text=[text],
        images=images,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        padding=True,
        return_tensors="pt",
    )
    shim = RopeShim(model_config)
    position_ids, _ = Qwen2_5_VLModel.get_rope_index(
        shim,
        input_ids=encoded["input_ids"],
        image_grid_thw=encoded["image_grid_thw"],
        attention_mask=encoded["attention_mask"],
    )
    return encoded, position_ids


def split_image_positions(input_ids, image_token_id: int, grids: torch.Tensor) -> tuple[torch.Tensor, ...]:
    positions = torch.nonzero(input_ids[0] == image_token_id, as_tuple=False).flatten()
    counts = [int(grid[0] * grid[1] * grid[2] // 4) for grid in grids]
    if sum(counts) != positions.numel():
        raise RuntimeError(f"Image placeholder mismatch: {sum(counts)} expected, {positions.numel()} found")
    return tuple(positions.split(counts))


def embeddings_with_visuals(text_model, input_ids, frame_positions, visuals):
    embeddings = text_model.embed_tokens(input_ids)
    for positions, visual in zip(frame_positions, visuals):
        if positions.numel() != visual.shape[0]:
            raise RuntimeError(f"Visual token mismatch: {positions.numel()} vs {visual.shape[0]}")
        embeddings[0, positions] = visual.to(dtype=embeddings.dtype, device=embeddings.device)
    return embeddings


def cache_layers(past_key_values):
    if hasattr(past_key_values, "to_legacy_cache"):
        return tuple(past_key_values.to_legacy_cache())
    if isinstance(past_key_values, (tuple, list)):
        return tuple(past_key_values)
    if hasattr(past_key_values, "layers"):
        return tuple((layer.keys, layer.values) for layer in past_key_values.layers)
    raise TypeError(type(past_key_values))


@torch.inference_mode()
def full_prefill(model, embeddings, attention_mask, position_ids, frame_positions) -> MultiFramePrefill:
    begin = time.perf_counter()
    output = model(
        inputs_embeds=embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=True,
        return_dict=True,
    )
    latency_ms = (time.perf_counter() - begin) * 1000
    logits = F.linear(output.last_hidden_state[:, -1].float(), model.embed_tokens.weight.float())[0]
    positions = torch.cat(frame_positions)
    return MultiFramePrefill(
        layers=cache_layers(output.past_key_values),
        image_positions=positions,
        frame_positions=frame_positions,
        first_log_probs=logits.log_softmax(dim=-1).cpu(),
        latency_ms=latency_ms,
        active_ratio=1.0,
    )


def causal_mask(query_positions: torch.Tensor, sequence_length: int, dtype: torch.dtype):
    keys = torch.arange(sequence_length, device=query_positions.device)
    allowed = keys[None, :] <= query_positions[:, None]
    mask = torch.zeros(allowed.shape, dtype=dtype, device=query_positions.device)
    mask.masked_fill_(~allowed, torch.finfo(dtype).min)
    return mask[None, None]


def build_active_mask(sequence_length: int, frame_positions, frame_refresh_masks, device):
    active = torch.ones(sequence_length, dtype=torch.bool, device=device)
    for index, positions in enumerate(frame_positions):
        if index == 0:
            active[positions] = True
        else:
            active[positions] = frame_refresh_masks[index].to(device)
    return active


@torch.inference_mode()
def adjacent_frame_partial_prefill(
    model,
    embeddings: torch.Tensor,
    position_ids: torch.Tensor,
    frame_positions: tuple[torch.Tensor, ...],
    frame_refresh_masks: tuple[torch.Tensor, ...],
) -> MultiFramePrefill:
    """Skip attention/MLP for low-delta visual tokens while retaining all frame slots.

    Unrefreshed visual hidden states are copied from the preceding frame at the
    same spatial token. K/V are projected at the target slot and receive the
    target M-RoPE position, avoiding invalid reuse of already-rotated keys.
    """

    sequence_length = int(embeddings.shape[1])
    device = embeddings.device
    frame_positions = tuple(item.to(device) for item in frame_positions)
    token_counts = {item.numel() for item in frame_positions}
    if len(token_counts) != 1:
        raise ValueError(f"All frames must have the same visual grid, got {sorted(token_counts)}")
    active_mask = build_active_mask(sequence_length, frame_positions, frame_refresh_masks, device)
    query_positions = torch.nonzero(active_mask, as_tuple=False).flatten()
    mixed_hidden = embeddings.clone()
    for frame_index in range(1, len(frame_positions)):
        inactive = ~frame_refresh_masks[frame_index].to(device)
        target = frame_positions[frame_index][inactive]
        source = frame_positions[frame_index - 1][inactive]
        mixed_hidden[0, target] = mixed_hidden[0, source]

    position_embeddings = model.rotary_emb(embeddings, position_ids)
    cos_full, sin_full = position_embeddings
    attention_mask = causal_mask(query_positions, sequence_length, embeddings.dtype)
    mixed_layers = []
    begin = time.perf_counter()

    for layer in model.layers:
        normalized_full = layer.input_layernorm(mixed_hidden)
        attention = layer.self_attn
        query_full = attention.q_proj(normalized_full)
        key_full = attention.k_proj(normalized_full)
        value_full = attention.v_proj(normalized_full)
        query_full = query_full.view(1, sequence_length, attention.num_heads, attention.head_dim).transpose(1, 2)
        key_full = key_full.view(1, sequence_length, attention.num_key_value_heads, attention.head_dim).transpose(1, 2)
        value_full = value_full.view(1, sequence_length, attention.num_key_value_heads, attention.head_dim).transpose(1, 2)
        query_full, key_full = apply_multimodal_rotary_pos_emb(
            query_full,
            key_full,
            cos_full,
            sin_full,
            attention.rope_scaling["mrope_section"],
        )
        mixed_layers.append((key_full, value_full))
        query = query_full.index_select(2, query_positions)
        attention_output, _ = sdpa_attention_forward(
            attention,
            query,
            key_full,
            value_full,
            attention_mask,
            dropout=0.0,
            scaling=attention.scaling,
            is_causal=False,
        )
        attention_output = attention_output.reshape(1, query_positions.numel(), -1).contiguous()
        residual = mixed_hidden.index_select(1, query_positions)
        active_hidden = residual + attention.o_proj(attention_output)
        active_hidden = active_hidden + layer.mlp(layer.post_attention_layernorm(active_hidden))

        next_hidden = mixed_hidden.clone()
        next_hidden.index_copy_(1, query_positions, active_hidden)
        for frame_index in range(1, len(frame_positions)):
            inactive = ~frame_refresh_masks[frame_index].to(device)
            target = frame_positions[frame_index][inactive]
            source = frame_positions[frame_index - 1][inactive]
            next_hidden[0, target] = next_hidden[0, source]
        mixed_hidden = next_hidden

    latency_ms = (time.perf_counter() - begin) * 1000
    final_hidden = model.norm(mixed_hidden[:, -1:])
    logits = F.linear(final_hidden[:, -1].float(), model.embed_tokens.weight.float())[0]
    return MultiFramePrefill(
        layers=tuple(mixed_layers),
        image_positions=torch.cat(frame_positions),
        frame_positions=frame_positions,
        first_log_probs=logits.log_softmax(dim=-1).cpu(),
        latency_ms=latency_ms,
        active_ratio=float(active_mask.float().mean()),
    )


def replace_visual_kv(layers, frame_positions, reconstructed_frames):
    replaced = []
    for layer_index, (keys, values) in enumerate(layers):
        keys = keys.clone()
        values = values.clone()
        for positions, frame in zip(frame_positions, reconstructed_frames):
            keys[0, :, positions, :] = frame.keys[layer_index].to(keys.dtype)
            values[0, :, positions, :] = frame.values[layer_index].to(values.dtype)
        replaced.append((keys, values))
    return tuple(replaced)


@torch.inference_mode()
def greedy_generate(model, tokenizer, prefill, position_ids, max_new_tokens=8, replacement_layers=None):
    token = int(prefill.first_log_probs.argmax())
    generated = [token]
    layers = replacement_layers if replacement_layers is not None else prefill.layers
    cache = DynamicCache.from_legacy_cache(tuple(layers))
    sequence_length = int(layers[0][0].shape[2])
    next_position = position_ids[:, :, -1:] + 1
    while len(generated) < max_new_tokens and token != tokenizer.eos_token_id:
        output = model(
            input_ids=torch.tensor([[token]], dtype=torch.long, device=next(model.parameters()).device),
            attention_mask=torch.ones((1, sequence_length + len(generated)), dtype=torch.long),
            position_ids=next_position,
            cache_position=torch.tensor([sequence_length + len(generated) - 1], dtype=torch.long),
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        logits = F.linear(output.last_hidden_state[:, -1].float(), model.embed_tokens.weight.float())[0]
        token = int(logits.argmax())
        generated.append(token)
        cache = output.past_key_values
        next_position = next_position + 1
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def extract_choice(text: str) -> str | None:
    match = re.search(r"(?:^|[\s(])([A-D])(?:$|[\s).,:])", text.strip(), flags=re.IGNORECASE)
    return None if match is None else match.group(1).upper()


def distribution_metrics(reference: torch.Tensor, candidate: torch.Tensor, label_id: int):
    return {
        "kl": float(F.kl_div(candidate, reference.exp(), reduction="sum", log_target=False)),
        "label_logprob_delta": float(candidate[label_id] - reference[label_id]),
        "top1_match": bool(candidate.argmax() == reference.argmax()),
    }
