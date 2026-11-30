# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Dexmal
# Modifications informed by MIT-licensed work of Limx Dynamics (2026).
# Modified: generic shapes, affine/residual modes, dtype and output contracts.
# See THIRD_PARTY_NOTICES.md for provenance and license terms.
"""Rowwise FP32 statistics with optional residual and adaptive affine fusion."""

import torch
import triton
import triton.language as tl

from ._checks import compatible, epsilon, output, tensor


@triton.jit
def _norm(X, W, B, R, S, T, Y, SUM, K: tl.constexpr, EPS: tl.constexpr,
          LN: tl.constexpr, HAS_W: tl.constexpr, HAS_B: tl.constexpr,
          HAS_R: tl.constexpr, HAS_STYLE: tl.constexpr, ROW_STYLE: tl.constexpr,
          BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    value = tl.load(X + row * K + col, col < K, 0).to(tl.float32)
    if HAS_R:
        residual = tl.load(R + row * K + col, col < K, 0).to(tl.float32)
        value = (value + residual).to(X.dtype.element_ty).to(tl.float32)
        tl.store(SUM + row * K + col, value, col < K)
    if LN:
        mean = tl.sum(value, 0) / K
        value = tl.where(col < K, value - mean, 0.)
    factor = tl.rsqrt(tl.sum(value * value, 0) / K + EPS)
    value = value * factor
    if HAS_W:
        value *= tl.load(W + col, col < K, 0).to(tl.float32)
    if HAS_B:
        value += tl.load(B + col, col < K, 0).to(tl.float32)
    if HAS_STYLE:
        offset = row * K if ROW_STYLE else 0
        scale = tl.load(S + offset + col, col < K, 0).to(tl.float32)
        shift = tl.load(T + offset + col, col < K, 0).to(tl.float32)
        value = value * (1. + scale) + shift
    tl.store(Y + row * K + col, value, col < K)


def normalize(x, weight=None, bias=None, *, kind="rms", eps=1e-6,
              residual=None, scale=None, shift=None, out=None, residual_out=None):
    """Return norm, or (norm, rounded residual sum) when residual is supplied.

    Style is either [K] shared by all rows or exactly x.shape (rowwise).
    RMS affine weights are literal gamma, not an implicit 1+gamma.
    """
    tensor(x)
    epsilon(eps)
    if x.ndim < 1 or x.shape[-1] > 16384:
        raise ValueError("normalization requires 1 <= K <= 16384")
    if kind not in ("rms", "layer"):
        raise ValueError("kind must be rms or layer")
    compatible(x, weight, bias, residual, scale, shift)
    k = x.shape[-1]
    for value in (weight, bias):
        if value is not None and value.shape != (k,):
            raise ValueError("affine parameters must have shape [K]")
    if residual is not None and residual.shape != x.shape:
        raise ValueError("residual must match x exactly")
    if (scale is None) != (shift is None):
        raise ValueError("scale and shift must be provided together")
    if scale is not None and (scale.shape != shift.shape or
                              scale.shape not in ((k,), x.shape)):
        raise ValueError("style must be shared [K] or rowwise x.shape")
    if residual is None and residual_out is not None:
        raise ValueError("residual_out requires residual")
    inputs = (weight, bias, residual, scale, shift)
    y = output(x, x.shape, out, inputs=inputs)
    summed = output(x, x.shape, residual_out, inputs=(*inputs, y)) if residual is not None else y
    with torch.cuda.device(x.device):
        _norm[(x.numel() // k,)](
            x, weight, bias, residual, scale, shift, y, summed, k, eps,
            kind == "layer", weight is not None, bias is not None,
            residual is not None, scale is not None,
            scale is not None and scale.shape == x.shape,
            triton.next_power_of_2(k))
    return (y, summed) if residual is not None else y


def rms_norm(x, gamma=None, eps=1e-6, *, out=None):
    return normalize(x, gamma, eps=eps, out=out)


def layer_norm(x, weight=None, bias=None, eps=1e-5, *, out=None):
    return normalize(x, weight, bias, kind="layer", eps=eps, out=out)


@triton.jit
def _factor(X, F, K: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * K + col, col < K, 0).to(tl.float32)
    tl.store(F + row, tl.rsqrt(tl.sum(x * x, 0) / K + EPS))


def rms_factor(x, eps=1e-6, *, out=None):
    import torch

    tensor(x, ndim=2)
    epsilon(eps)
    if x.shape[1] > 16384:
        raise ValueError("RMS factor requires K <= 16384")
    result = output(x, (x.shape[0],), out, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _factor[(x.shape[0],)](x, result, x.shape[1], eps, triton.next_power_of_2(x.shape[1]))
    return result
