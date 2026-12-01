"""Qwen RoPE with the native text/vision rounding boundaries and no FMA."""

import torch
import triton
import triton.language as tl

from ..dispatch import record_variant


@triton.jit
def _partial_rope(
    X,
    C,
    S,
    Y,
    H: tl.constexpr,
    L: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    XS0: tl.constexpr,
    XS1: tl.constexpr,
    XS2: tl.constexpr,
    XS3: tl.constexpr,
    CS0: tl.constexpr,
    CS1: tl.constexpr,
    CS2: tl.constexpr,
    COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
    PRODUCT_FP32: tl.constexpr = False,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = i % D
    pos = i // D % L
    head = i // (D * L) % H
    batch = i // (D * L * H)
    base = batch * XS0 + head * XS1 + pos * XS2
    x = tl.load(X + base + d * XS3, i < COUNT, 0).to(tl.float32)
    rd = tl.where(d < R // 2, d + R // 2, d - R // 2)
    other = tl.load(X + base + rd * XS3, (i < COUNT) & (d < R), 0).to(tl.float32)
    other = tl.where(d < R // 2, -other, other)
    c = tl.load(C + batch * CS0 + pos * CS1 + d * CS2, (i < COUNT) & (d < R), 0).to(tl.float32)
    s = tl.load(S + batch * CS0 + pos * CS1 + d * CS2, (i < COUNT) & (d < R), 0).to(tl.float32)
    a, b = x * c, other * s
    if not PRODUCT_FP32:
        a = a.to(Y.dtype.element_ty).to(tl.float32)
        b = b.to(Y.dtype.element_ty).to(tl.float32)
    tl.store(Y + i, tl.where(d < R, a + b, x), i < COUNT)


def partial_rotary(q, k, cos, sin):
    supported = (
        q.ndim == 4
        and k.ndim == 4
        and q.shape[0] == k.shape[0] == 1
        and q.shape[2] in (100, 110)
        and q.shape[-1] == k.shape[-1] == 256
        and q.is_cuda
        and k.is_cuda
        and q.dtype == k.dtype == cos.dtype == sin.dtype == torch.bfloat16
        and cos.shape == sin.shape == (1, q.shape[2], 64)
    )
    if not supported:
        record_variant("partial_rotary", "ae", q, implementation="native_guard_fallback")
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

        return apply_rotary_pos_emb(q, k, cos, sin)
    record_variant("partial_rotary", "ae", q)
    results = []
    for x in (q, k):
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        _partial_rope[(triton.cdiv(x.numel(), 256),)](
            x,
            cos,
            sin,
            out,
            x.shape[1],
            x.shape[2],
            x.shape[3],
            cos.shape[-1],
            *x.stride(),
            *cos.stride(),
            x.numel(),
            256,
            enable_fp_fusion=False,
        )
        results.append(out)
    return tuple(results)


def vision_rotary(q, k, cos, sin):
    supported = (
        q.shape == k.shape == (768, 16, 64)
        and cos.shape == sin.shape == (768, 64)
        and q.is_cuda
        and k.is_cuda
        and q.dtype == k.dtype == torch.bfloat16
        and cos.dtype == sin.dtype
        and cos.dtype in (torch.float32, torch.bfloat16)
    )
    if not supported:
        record_variant("vision_rotary", "vision", q, implementation="native_guard_fallback")
        return _native_vision_rotary(q, k, cos, sin)
    record_variant("vision_rotary", "vision", q)
    results = []
    cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    for x in (q, k):
        x = x.permute(1, 0, 2).unsqueeze(0)
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        _partial_rope[(triton.cdiv(x.numel(), 256),)](
            x,
            cos,
            sin,
            out,
            x.shape[1],
            x.shape[2],
            x.shape[3],
            cos.shape[-1],
            *x.stride(),
            *cos.stride(),
            x.numel(),
            256,
            PRODUCT_FP32=True,
            enable_fp_fusion=False,
        )
        results.append(out[0].permute(1, 0, 2))
    return tuple(results)


def _native_vision_rotary(q, k, cos, sin):
    orig_q_dtype, orig_k_dtype = q.dtype, k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()

    def rotate(x):
        return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)

    return ((q * cos) + (rotate(q) * sin)).to(orig_q_dtype), ((k * cos) + (rotate(k) * sin)).to(orig_k_dtype)
