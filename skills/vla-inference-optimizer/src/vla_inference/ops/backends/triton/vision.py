# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Dexmal
# Modified: generic NHWC dimensions and masked patch-projection/position writes.
# See THIRD_PARTY_NOTICES.md for provenance and license terms.

import torch
import triton
import triton.language as tl

from ._checks import compatible, output, tensor


@triton.jit
def _patch(X, W, BIAS, POS, Y, B: tl.constexpr, H: tl.constexpr, WID: tl.constexpr,
           C: tl.constexpr, P: tl.constexpr, N: tl.constexpr,
           HAS_BIAS: tl.constexpr, HAS_POS: tl.constexpr,
           BM: tl.constexpr = 16, BN: tl.constexpr = 32, BK: tl.constexpr = 32):
    T: tl.constexpr = (H // P) * (WID // P)
    K: tl.constexpr = P * P * C
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    batch = row // T
    token = row % T
    top = (token // (WID // P)) * P
    left = (token % (WID // P)) * P
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for block in range(tl.cdiv(K, BK)):
        k = block * BK + kk
        y = top[:, None] + (k // (P * C))[None, :]
        x = left[:, None] + ((k // C) % P)[None, :]
        offset = ((batch[:, None] * H + y) * WID + x) * C + (k % C)[None, :]
        pixels = tl.load(X + offset, (row[:, None] < B * T) & (k[None, :] < K), 0)
        weight = tl.load(W + k[:, None] * N + col[None, :],
                         (k[:, None] < K) & (col[None, :] < N), 0)
        acc = tl.dot(pixels, weight, acc)
    if HAS_BIAS:
        acc += tl.load(BIAS + col, col < N, 0)[None, :].to(tl.float32)
    if HAS_POS:
        acc += tl.load(POS + token[:, None] * N + col[None, :],
                       (row[:, None] < B * T) & (col[None, :] < N), 0).to(tl.float32)
    tl.store(Y + row[:, None] * N + col[None, :], acc,
             (row[:, None] < B * T) & (col[None, :] < N))


def patch_embed(images, weight, bias=None, position=None, *, patch_size, out=None):
    """NHWC images -> [B,patches,N], nonoverlapping patches without padding.

    Weight [P*P*C,N] uses (patch_y,patch_x,channel) order. Converting Conv2d
    [N,C,P,P] requires permute(2,3,1,0).reshape(P*P*C,N), not plain flatten.
    Input preprocessing/resizing is caller-owned and unchanged.
    """
    tensor(images, ndim=4, dtypes=(torch.float16, torch.bfloat16))
    tensor(weight, ndim=2)
    compatible(images, weight, bias, position)
    b, h, w, c = images.shape
    if type(patch_size) is not int or patch_size <= 0 or h % patch_size or w % patch_size:
        raise ValueError("patch_size must divide image height and width")
    p = patch_size
    if weight.shape[0] != p * p * c:
        raise ValueError("weight must be [P*P*C,N]")
    n = weight.shape[1]
    t = (h // p) * (w // p)
    if bias is not None and bias.shape != (n,):
        raise ValueError("bias must be [N]")
    if position is not None and position.shape != (t, n):
        raise ValueError("position must be [patches,N]")
    result = output(images, (b, t, n), out, inputs=(weight, bias, position))
    with torch.cuda.device(images.device):
        _patch[(triton.cdiv(b * t, 16), triton.cdiv(n, 32))](
            images, weight, bias, position, result, b, h, w, c, p, n,
            bias is not None, position is not None)
    return result
