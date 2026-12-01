"""Independent FP32 arithmetic oracles for fused kernels, not native-path parity."""

import torch

from .norm import layer_norm, rms_norm
from .rope import rope_interleaved


def linear_epilogue(x, weight, bias=None, *, residual=None, gate=None,
                    row_scale=None, activation="none"):
    y = x.float() @ weight.float()
    if row_scale is not None:
        y = y * row_scale.float()[:, None]
    if bias is not None:
        y = y + bias.float()
    if activation == "silu":
        y = torch.nn.functional.silu(y)
    elif activation == "gelu_tanh":
        y = torch.nn.functional.gelu(y, approximate="tanh")
    elif activation != "none":
        raise ValueError("unsupported activation")
    if gate is not None:
        y = y * gate.float()
    if residual is not None:
        y = y + residual.float()
    return y.to(x.dtype)


def adaptive_norm(x, scale, shift, *, kind="rms", eps=1e-6):
    value = x.float()
    if kind == "rms":
        norm = rms_norm(value, eps=eps)
    elif kind == "layer":
        norm = layer_norm(value, eps=eps)
    else:
        raise ValueError("unsupported norm")
    return (norm * (1 + scale.float()) + shift.float()).to(x.dtype)


def packed_gate_up(x, packed_weight, *, activation="gelu_tanh"):
    projected = x.float() @ packed_weight.float()
    gate, up = projected[:, 0::2], projected[:, 1::2]
    if activation == "gelu_tanh":
        gate = torch.nn.functional.gelu(gate, approximate="tanh")
    elif activation == "silu":
        gate = torch.nn.functional.silu(gate)
    else:
        raise ValueError("unsupported activation")
    return (gate * up).to(x.dtype)


def qkv_rope(x, weight, cosine, sine, *, q_heads, kv_heads, head_dim):
    projected = (x.float() @ weight.float()).to(x.dtype)
    q, k, v = projected.split((q_heads * head_dim, kv_heads * head_dim, kv_heads * head_dim), -1)
    q = q.reshape(-1, q_heads, head_dim)
    k = k.reshape(-1, kv_heads, head_dim)
    c, s = cosine.float()[:, None, :], sine.float()[:, None, :]
    return (rope_interleaved(q.float(), c, s).to(x.dtype),
            rope_interleaved(k.float(), c, s).to(x.dtype),
            v.reshape(-1, kv_heads, head_dim))


def masked_softmax(logits, valid_prefix_length, *, prefix_capacity=None):
    n = logits.shape[-1]
    prefix = n if prefix_capacity is None else prefix_capacity
    col = torch.arange(n, device=logits.device)
    valid = valid_prefix_length.clamp(0, prefix)
    mask = (col < valid) | (col >= prefix)
    y = logits.float().masked_fill(~mask, -torch.inf)
    # An empty allowed set has the explicit all-zero contract.
    return torch.nan_to_num(y.softmax(-1), nan=0.).to(logits.dtype)


def concat_position(state, future, action, position=None):
    if position is not None:
        action = action + position[:action.shape[1]]
    return torch.cat((state, future[None].expand(state.shape[0], -1, -1), action), dim=1)
