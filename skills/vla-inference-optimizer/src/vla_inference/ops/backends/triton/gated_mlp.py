# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Dexmal
# Modifications informed by MIT-licensed work of Limx Dynamics (2026).
# Modified: generic masked shapes, explicit activation and output ownership.
# See THIRD_PARTY_NOTICES.md for provenance and license terms.

import torch
import triton
import triton.language as tl

from ._checks import compatible, output, tensor


@triton.jit
def _packed(X, W, Y, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
            ACT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * (2 * BN) + tl.arange(0, 2 * BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, 2 * BN), tl.float32)
    for block in range(tl.cdiv(K, BK)):
        k = block * BK + kk
        x = tl.load(X + row[:, None] * K + k[None, :],
                    (row[:, None] < M) & (k[None, :] < K), 0)
        w = tl.load(W + k[:, None] * (2 * N) + col[None, :],
                    (k[:, None] < K) & (col[None, :] < 2 * N), 0)
        acc = tl.dot(x, w, acc)
    gate, up = tl.split(acc.reshape(BM, BN, 2))
    if ACT == "silu":
        gate *= tl.sigmoid(gate)
    else:
        gate *= tl.sigmoid(1.5957691216057308 * gate * (1. + 0.044715 * gate * gate))
    col_out = tl.program_id(1) * BN + tl.arange(0, BN)
    tl.store(Y + row[:, None] * N + col_out[None, :], gate * up,
             (row[:, None] < M) & (col_out[None, :] < N))


def packed_gate_up(x, packed_weight, *, activation="gelu_tanh", tile=(32, 32, 32), out=None):
    """Fused two projections + activation + product; excludes down projection."""
    tensor(x, ndim=2, dtypes=(torch.float16, torch.bfloat16))
    tensor(packed_weight, ndim=2)
    compatible(x, packed_weight)
    if packed_weight.shape[0] != x.shape[1] or packed_weight.shape[1] % 2:
        raise ValueError("packed weight must have shape [K,2N]")
    if activation not in ("gelu_tanh", "silu"):
        raise ValueError("unsupported activation")
    if len(tile) != 3 or any(type(v) is not int or v not in (16, 32, 64) for v in tile):
        raise ValueError("tile dimensions must be 16,32,64")
    m, k = x.shape
    n = packed_weight.shape[1] // 2
    result = output(x, (m, n), out, inputs=(packed_weight,))
    bm, bn, bk = tile
    with torch.cuda.device(x.device):
        _packed[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
            x, packed_weight, result, m, k, n, activation, bm, bn, bk)
    return result
