# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Dexmal
# Modifications informed by MIT-licensed work of Limx Dynamics (2026).
# Modified: masked tails, explicit epilogue, FP32 Split-K, reusable buffers.
# See THIRD_PARTY_NOTICES.md for provenance and license terms.
"""GEMM epilogues and optional Split-K. Weight convention is always [K, N]."""

import torch
import triton
import triton.language as tl

from ._checks import compatible, output, tensor


@triton.jit
def _epilogue(acc, B, R, G, F, rows, cols, M: tl.constexpr, N: tl.constexpr,
              BIAS: tl.constexpr, RES: tl.constexpr, GATE: tl.constexpr,
              ROW_GATE: tl.constexpr, FACTOR: tl.constexpr, ACT: tl.constexpr):
    if FACTOR:
        acc *= tl.load(F + rows, rows < M, 0)[:, None]
    if BIAS:
        acc += tl.load(B + cols, cols < N, 0)[None, :].to(tl.float32)
    if ACT == "silu":
        acc *= tl.sigmoid(acc)
    elif ACT == "gelu_tanh":
        acc *= tl.sigmoid(1.5957691216057308 * acc * (1 + 0.044715 * acc * acc))
    if GATE:
        if ROW_GATE:
            gate = tl.load(G + rows[:, None] * N + cols[None, :],
                           (rows[:, None] < M) & (cols[None, :] < N), 0).to(tl.float32)
        else:
            gate = tl.load(G + cols, cols < N, 0)[None, :].to(tl.float32)
        acc *= gate
    if RES:
        acc += tl.load(R + rows[:, None] * N + cols[None, :],
                       (rows[:, None] < M) & (cols[None, :] < N), 0).to(tl.float32)
    return acc


@triton.jit
def _gemm(X, W, Y, PART, B, R, G, F, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          BIAS: tl.constexpr, RES: tl.constexpr, GATE: tl.constexpr,
          ROW_GATE: tl.constexpr, FACTOR: tl.constexpr, ACT: tl.constexpr,
          SPLIT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    split = tl.program_id(2)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for block in range(split, tl.cdiv(K, BK), SPLIT):
        k = block * BK + kk
        x = tl.load(X + rows[:, None] * K + k[None, :],
                    (rows[:, None] < M) & (k[None, :] < K), 0)
        w = tl.load(W + k[:, None] * N + cols[None, :],
                    (k[:, None] < K) & (cols[None, :] < N), 0)
        acc = tl.dot(x, w, acc)
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    if SPLIT > 1:
        tl.store(PART + split * M * N + rows[:, None] * N + cols[None, :], acc, mask)
    else:
        acc = _epilogue(acc, B, R, G, F, rows, cols, M, N,
                        BIAS, RES, GATE, ROW_GATE, FACTOR, ACT)
        tl.store(Y + rows[:, None] * N + cols[None, :], acc, mask)


@triton.jit
def _merge(PART, Y, B, R, G, F, M: tl.constexpr, N: tl.constexpr,
           BIAS: tl.constexpr, RES: tl.constexpr, GATE: tl.constexpr,
           ROW_GATE: tl.constexpr, FACTOR: tl.constexpr, ACT: tl.constexpr,
           SPLIT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    acc = tl.zeros((BM, BN), tl.float32)
    for split in range(SPLIT):
        acc += tl.load(PART + split * M * N + rows[:, None] * N + cols[None, :], mask, 0)
    acc = _epilogue(acc, B, R, G, F, rows, cols, M, N,
                    BIAS, RES, GATE, ROW_GATE, FACTOR, ACT)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, mask)


def linear(x, weight, bias=None, *, residual=None, gate=None, row_scale=None,
           activation="none", split_k=1, tile=(32, 64, 32), num_warps=4,
           num_stages=3, out=None, workspace=None):
    """Y = activation((X @ W) * row_scale + bias) * gate + residual.

    FP32 epilogue, one final cast. This reorders native low-precision rounding;
    validate against the target model before selecting. Split-K uses FP32 partials.
    """
    tensor(x, ndim=2, dtypes=(torch.float16, torch.bfloat16))
    tensor(weight, ndim=2)
    compatible(x, weight, bias, residual, gate)
    m, k = x.shape
    if weight.shape[0] != k:
        raise ValueError("weight must have shape [K,N]")
    n = weight.shape[1]
    if bias is not None and bias.shape != (n,):
        raise ValueError("bias must be [N]")
    if residual is not None and residual.shape != (m, n):
        raise ValueError("residual must be [M,N]")
    if gate is not None and gate.shape not in ((n,), (m, n)):
        raise ValueError("gate must be shared [N] or rowwise [M,N]")
    if row_scale is not None:
        tensor(row_scale, ndim=1, dtypes=(torch.float32,))
        if row_scale.device != x.device or row_scale.shape != (m,):
            raise ValueError("row_scale must be FP32 [M] on the same device")
    if activation not in ("none", "silu", "gelu_tanh"):
        raise ValueError("unsupported activation")
    if type(split_k) is not int or split_k not in (1, 2, 4, 8):
        raise ValueError("split_k must be 1, 2, 4 or 8")
    if (len(tile) != 3 or any(type(v) is not int or v not in (16, 32, 64, 128) for v in tile[:2])
            or type(tile[2]) is not int or tile[2] not in (16, 32, 64, 128, 256)):
        raise ValueError("tile M/N must be 16..128 powers of two; K may also be 256")
    if (type(num_warps) is not int or type(num_stages) is not int or
            num_warps not in (4, 8) or num_stages not in (2, 3, 4)):
        raise ValueError("num_warps must be 4/8 and num_stages 2/3/4")
    y = output(x, (m, n), out, inputs=(weight, bias, residual, gate, row_scale))
    if split_k > 1:
        partial = output(x, (split_k, m, n), workspace, dtype=torch.float32,
                         inputs=(weight, bias, residual, gate, row_scale, y))
    elif workspace is not None:
        raise ValueError("workspace is only used with split_k > 1")
    else:
        partial = y
    bm, bn, bk = tile
    flags = (bias is not None, residual is not None, gate is not None,
             gate is not None and gate.ndim == 2, row_scale is not None, activation)
    with torch.cuda.device(x.device):
        _gemm[(triton.cdiv(m, bm), triton.cdiv(n, bn), split_k)](
            x, weight, y, partial, bias, residual, gate, row_scale, m, n, k,
            *flags, split_k, bm, bn, bk, num_warps=num_warps, num_stages=num_stages)
        if split_k > 1:
            _merge[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
                partial, y, bias, residual, gate, row_scale, m, n,
                *flags, split_k, bm, bn)
    return y


def rms_norm_linear(x, folded_weight, bias=None, *, eps=1e-6, factor_out=None, **kwargs):
    """Two kernels: RMS reduction then GEMM with row scaling; no normalized X buffer.

    Fold literal gamma into fixed [K,N] weights offline with fold_rms_scale.
    Equivalence is algebraic; BF16 cast movement needs separate numerical approval.
    """
    from .norm import rms_factor

    if "row_scale" in kwargs:
        raise ValueError("rms_norm_linear owns row_scale")
    factor = rms_factor(x, eps, out=factor_out)
    return linear(x, folded_weight, bias, row_scale=factor, **kwargs)
