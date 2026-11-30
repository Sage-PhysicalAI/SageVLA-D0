# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Dexmal
# Modified: explicit GQA, bounded loads, independent cosine/sine, owned outputs.
# See THIRD_PARTY_NOTICES.md for provenance and license terms.

import torch
import triton
import triton.language as tl

from ._checks import compatible, output, tensor


@triton.jit
def _qkv(X, W, C, S, Q, KEY, V, M: tl.constexpr, K: tl.constexpr,
         HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
         BM: tl.constexpr = 16, BN: tl.constexpr = 32, BK: tl.constexpr = 32):
    N: tl.constexpr = (HQ + 2 * HK) * D
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    start = tl.program_id(1) * BN
    col = start + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for block in range(tl.cdiv(K, BK)):
        k = block * BK + kk
        x = tl.load(X + row[:, None] * K + k[None, :],
                    (row[:, None] < M) & (k[None, :] < K), 0)
        w = tl.load(W + k[:, None] * N + col[None, :],
                    (k[:, None] < K) & (col[None, :] < N), 0)
        acc = tl.dot(x, w, acc)
    # Match a materialized low-precision projection before rotary arithmetic.
    acc = acc.to(X.dtype.element_ty).to(tl.float32)
    if start < (HQ + HK) * D:
        even, odd = tl.split(acc.reshape(BM, BN // 2, 2))
        pair = (start % D) // 2 + tl.arange(0, BN // 2)
        cosine = tl.load(C + row[:, None] * (D // 2) + pair[None, :], row[:, None] < M, 0).to(tl.float32)
        sine = tl.load(S + row[:, None] * (D // 2) + pair[None, :], row[:, None] < M, 0).to(tl.float32)
        acc = tl.interleave(even * cosine - odd * sine, odd * cosine + even * sine)
    if start < HQ * D:
        dest = Q + row[:, None] * (HQ * D) + col[None, :]
    elif start < (HQ + HK) * D:
        dest = KEY + row[:, None] * (HK * D) + (col[None, :] - HQ * D)
    else:
        dest = V + row[:, None] * (HK * D) + (col[None, :] - (HQ + HK) * D)
    tl.store(dest, acc, (row[:, None] < M) & (col[None, :] < N))


def qkv_rope(x, weight, cosine, sine, *, q_heads, kv_heads, head_dim, out=None):
    """[M,K]@[K,(Hq+2Hkv)D] -> Q[M,Hq,D], K/V[M,Hkv,D].

    Interleaved rotary convention only; cosine/sine are explicit [M,D/2].
    Projection has no bias, no Q/K norm, and no implicit position generation.
    """
    tensor(x, ndim=2, dtypes=(torch.float16, torch.bfloat16))
    tensor(weight, ndim=2)
    compatible(x, weight)
    if any(type(v) is not int or v <= 0 for v in (q_heads, kv_heads, head_dim)):
        raise ValueError("head counts and head_dim must be positive integers")
    if head_dim % 32 or q_heads % kv_heads:
        raise ValueError("head_dim must be divisible by 32; Hq must be divisible by Hkv")
    m, k = x.shape
    if weight.shape != (k, (q_heads + 2 * kv_heads) * head_dim):
        raise ValueError("packed Q/K/V weight shape mismatch")
    for value in (cosine, sine):
        tensor(value, ndim=2)
        if value.device != x.device or value.shape != (m, head_dim // 2):
            raise ValueError("cosine/sine must be [M,D/2] on the same device")
    if out is not None and len(out) != 3:
        raise ValueError("out must be a tuple of Q,K,V buffers")
    buffers = []
    for i, h in enumerate((q_heads, kv_heads, kv_heads)):
        buffers.append(output(x, (m, h, head_dim), None if out is None else out[i],
                              inputs=(weight, cosine, sine, *buffers)))
    with torch.cuda.device(x.device):
        _qkv[(triton.cdiv(m, 16), weight.shape[1] // 32)](
            x, weight, cosine, sine, *buffers, m, k, q_heads, kv_heads, head_dim)
    return tuple(buffers)
