"""Offline weight transforms. Never invoke packing inside a captured forward."""

import torch


def pack_gate_up(gate, up):
    """[K,N] pairs -> [K,2N], columns gate0,up0,gate1,up1,... ."""
    if gate.ndim != 2 or gate.shape != up.shape:
        raise ValueError("gate/up must have matching [K,N] shapes")
    if gate.device != up.device or gate.dtype != up.dtype:
        raise ValueError("gate/up must share device and dtype")
    return torch.stack((gate, up), dim=-1).flatten(-2).contiguous()


def fold_rms_scale(weight, gamma, *, offset=0.):
    """Fold (gamma+offset) into [K,N] in FP32, then restore weight dtype.

    offset=1 is explicit for zero-centered weights; no model-name inference.
    """
    if weight.ndim != 2 or gamma.shape != (weight.shape[0],):
        raise ValueError("expected weight [K,N] and gamma [K]")
    if weight.device != gamma.device:
        raise ValueError("weight/gamma device mismatch")
    return (weight.float() * (gamma.float() + offset)[:, None]).to(weight.dtype).contiguous()


def interleave_rope_weight(weight, heads, head_dim):
    """Convert split-half Q or K projection columns into adjacent rotary pairs.

    Apply separately to Q and K and use the matching interleaved rotary tables.
    Their dot product is invariant under the shared permutation. Never permute V
    or the attention output projection for this Q/K-only conversion.
    """
    if weight.ndim != 2 or head_dim <= 0 or head_dim % 2 or heads <= 0:
        raise ValueError("expected positive heads and even head_dim")
    if weight.shape[1] != heads * head_dim:
        raise ValueError("weight must have shape [K,heads*head_dim]")
    return weight.reshape(weight.shape[0], heads, 2, head_dim // 2).transpose(-1, -2).reshape_as(weight).contiguous()


def compose_affine(w1, b1, w2, b2):
    """Compose (x@w1+b1)@w2+b2 offline. No intervening activation is allowed.

    [I,H],[H],[H,O],[O] -> [I,O],[O]. FP32 composition changes rounding;
    retain original parameters for native fallback and validate target outputs.
    """
    if (w1.ndim != 2 or w2.ndim != 2 or w1.shape[1] != w2.shape[0]
            or b1.shape != (w1.shape[1],) or b2.shape != (w2.shape[1],)):
        raise ValueError("incompatible affine shapes")
    if any(t.device != w1.device or t.dtype != w1.dtype for t in (b1, w2, b2)):
        raise ValueError("affine parameters must share device and dtype")
    return ((w1.float() @ w2.float()).to(w1.dtype).contiguous(),
            (b1.float() @ w2.float() + b2.float()).to(w1.dtype).contiguous())
