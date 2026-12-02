"""Qwen3.5 attention helpers for cached three-axis VLM context."""

from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import Tensor, nn
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from .pose import require


@dataclass(frozen=True)
class LayerKV:
    key: Tensor
    value: Tensor


@dataclass(frozen=True)
class TextContext:
    layers: dict[int, LayerKV]
    mask: Tensor
    positions: Tensor  # [3, B, L]


def project_qkv(
    layer: nn.Module, hidden: Tensor, rotary, positions: Tensor, *, fused_rotary=None, projection=None
):
    attn = layer.self_attn
    x = layer.input_layernorm(hidden)
    shape = (*x.shape[:2], -1, attn.head_dim)
    if projection is None:
        query, key, value = attn.q_proj(x), attn.k_proj(x), attn.v_proj(x)
    else:
        query, key, value = projection(x, attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight)
    query, gate = query.view(*x.shape[:2], -1, 2 * attn.head_dim).chunk(2, -1)
    query = query.reshape(shape)
    key = key.view(shape)
    value = value.view(shape).transpose(1, 2)
    cos, sin = rotary(x, positions)
    if fused_rotary is None:
        query = attn.q_norm(query).transpose(1, 2)
        key = attn.k_norm(key).transpose(1, 2)
        query, key = qwen.apply_rotary_pos_emb(query, key, cos, sin)
    else:
        query = fused_rotary(query, attn.q_norm, cos, sin)
        key = fused_rotary(key, attn.k_norm, cos, sin)
    return query, key, value, gate.reshape(*x.shape[:2], -1)


def project_kv(layer: nn.Module, hidden: Tensor, rotary, positions: Tensor) -> LayerKV:
    """Compute only the final VLM layer outputs that the experts consume."""
    attn = layer.self_attn
    x = layer.input_layernorm(hidden)
    shape = (*x.shape[:2], -1, attn.head_dim)
    key = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
    value = attn.v_proj(x).view(shape).transpose(1, 2)
    cos, sin = rotary(x, positions)
    _, key = qwen.apply_rotary_pos_emb(torch.zeros_like(key), key, cos, sin)
    return LayerKV(key, value)


def attend(layer: nn.Module, query: Tensor, key: Tensor, value: Tensor, allowed: Tensor) -> Tensor:
    attn = layer.self_attn
    key = qwen.repeat_kv(key, attn.num_key_value_groups)
    value = qwen.repeat_kv(value, attn.num_key_value_groups)
    out = functional.scaled_dot_product_attention(
        query, key, value, attn_mask=allowed[:, None], dropout_p=0.0, scale=attn.scaling
    )
    return out.transpose(1, 2).contiguous().flatten(2)


def finish_full(layer: nn.Module, hidden: Tensor, out: Tensor, gate: Tensor) -> Tensor:
    out = out * gate.sigmoid()
    projected = layer.self_attn.o_proj(out.to(layer.self_attn.o_proj.weight.dtype))
    return residual_mlp(layer, hidden, projected)


def linear_layer(layer: nn.Module, hidden: Tensor, mask: Tensor) -> Tensor:
    out = layer.linear_attn(
        hidden_states=layer.input_layernorm(hidden),
        cache_params=None,
        cache_position=None,
        attention_mask=mask,
    )
    return residual_mlp(layer, hidden, out)


def residual_mlp(layer, hidden, out):
    hidden = hidden + out
    return hidden + layer.mlp(layer.post_attention_layernorm(hidden).to(layer.mlp.up_proj.weight.dtype))


def suffix_positions(context: TextContext, length: int) -> Tensor:
    """Continue the three MRoPE axes, ignoring padded prefix positions."""
    if context.positions.shape != (3, *context.mask.shape):
        raise ValueError("SageVLA D0 requires three-axis MRoPE positions")
    last = context.positions.masked_fill(~context.mask[None], -1).amax(-1, keepdim=True)
    return last + torch.arange(1, length + 1, device=context.mask.device)[None, None]


def joint_attention_plan(expert, hidden, context, *, check, reuse_rotary=False):
    batch, length = hidden.shape[:2]
    if context.mask.dtype != torch.bool:
        raise ValueError("Incompatible context protocol/mask")
    expected_layers = {i for i, layer in enumerate(expert.layers) if layer.layer_type == "full_attention"}
    if set(context.layers) != expected_layers or context.mask.shape[0] != batch:
        raise ValueError("Context layers or batch do not match expert")
    check(context.mask.any(-1).all(), "Empty context")
    positions = suffix_positions(context, length)
    # All trajectory slots are the current generated trajectory, not clean observations.
    # Full-attention layers read the whole generated block; linear layers retain
    # pretrained causal recurrence and reset it on every solve step.
    if length < 2:
        raise ValueError("Expected metadata prefix and trajectory tokens")
    own_mask = torch.ones(batch, length, length, dtype=torch.bool, device=hidden.device)
    # Metadata reads context and itself; trajectory reads metadata and its full block.
    own_mask[:, 0, 1:] = False
    allowed = torch.cat((context.mask[:, None, :].expand(-1, length, -1), own_mask), -1)
    valid = torch.ones(batch, length, dtype=torch.bool, device=hidden.device)
    rotary = expert.rotary_emb
    if reuse_rotary:
        table = rotary(hidden, positions)

        def rotary(*_):
            return table

    return valid, allowed, positions, rotary


def run_joint_expert(
    expert: nn.Module, hidden: Tensor, context: TextContext, *, check=require, plan=None
) -> Tensor:
    if plan is None:
        plan = joint_attention_plan(expert, hidden, context, check=check)
    valid, allowed, positions, rotary = plan
    batch = hidden.shape[0]
    for index, layer in enumerate(expert.layers):
        if layer.layer_type == "linear_attention":
            hidden = linear_layer(layer, hidden, valid)
        else:
            query, key, value, gate = project_qkv(layer, hidden, rotary, positions)
            prefix = context.layers[index]
            expected = (
                batch,
                layer.self_attn.config.num_key_value_heads,
                context.mask.shape[1],
                layer.self_attn.head_dim,
            )
            if prefix.key.shape != expected or prefix.value.shape != expected:
                raise ValueError(f"Invalid K/V geometry at layer {index}")
            # torch.cat creates new tensors; input cache is never appended to or detached.
            key = torch.cat((prefix.key.to(key.dtype), key), 2)
            value = torch.cat((prefix.value.to(value.dtype), value), 2)
            hidden = finish_full(layer, hidden, attend(layer, query, key, value, allowed), gate)
    return expert.norm(hidden)
