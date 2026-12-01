# Copyright 2026 Limx Dynamics
# SPDX-License-Identifier: Apache-2.0
# Modified: standalone tensor API, explicit GQA/mask contracts, no model module.
# See THIRD_PARTY_NOTICES.md and LICENSES/Apache-2.0.txt.
"""Opt-in FP32 math attention for reference and numerical protection."""

import torch


def math_attention_fp32(query, key, value, mask=None, *, scale=None, is_causal=False):
    """Q[B,Hq,Lq,D], K[B,Hkv,Lk,D], V[B,Hkv,Lk,Dv] -> FP32 [B,Hq,Lq,Dv].

    Boolean mask uses True=allowed; floating mask is additive, with no slicing.
    Choose either explicit mask or implicit causal mode. For cached suffixes,
    use an explicit offset-aware mask; causal=True uses SDPA's top-left origin.
    Disables autocast and requests PyTorch's MATH backend. No speed claim.
    """
    for tensor in (query, key, value):
        if tensor.ndim != 4 or not tensor.is_floating_point() or not tensor.numel():
            raise ValueError("attention inputs must be nonempty floating rank-4 tensors")
        if tensor.device != query.device:
            raise ValueError("attention input devices must agree")
    b, hq, lq, d = query.shape
    hk, lk = key.shape[1:3]
    if (key.shape[0] != b or value.shape[:3] != (b, hk, lk)
            or key.shape[-1] != d or hq % hk):
        raise ValueError("attention batch, head, sequence or feature shape mismatch")
    if mask is not None:
        if is_causal:
            raise ValueError("choose explicit mask or is_causal, not both")
        if mask.device != query.device or (mask.dtype != torch.bool and not mask.is_floating_point()):
            raise ValueError("mask must be boolean or floating on the same device")
        try:
            valid_shape = torch.broadcast_shapes(mask.shape, (b, hq, lq, lk))
        except RuntimeError as error:
            raise ValueError("mask cannot broadcast to attention scores") from error
        if valid_shape != (b, hq, lq, lk):
            raise ValueError("mask cannot expand the attention score shape")
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with torch.autocast(device_type=query.device.type, enabled=False):
        k = key.float().repeat_interleave(hq // hk, dim=1)
        v = value.float().repeat_interleave(hq // hk, dim=1)
        actual_mask = mask.float() if mask is not None and mask.is_floating_point() else mask
        with sdpa_kernel(SDPBackend.MATH):
            return torch.nn.functional.scaled_dot_product_attention(
                query.float(), k, v, attn_mask=actual_mask, dropout_p=0.,
                scale=scale, is_causal=is_causal)
