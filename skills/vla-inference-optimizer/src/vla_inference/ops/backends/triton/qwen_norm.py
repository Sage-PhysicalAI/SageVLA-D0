"""Qwen3.5 RMSNorm: FP32 statistics and FP32 (1 + weight), then output cast."""

import torch
import triton
import triton.language as tl

from ._checks import compatible, epsilon, output, tensor


@triton.jit
def _qwen_rms(X, W, Y, K: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * K + col, col < K, 0).to(tl.float32)
    w = tl.load(W + col, col < K, 0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, 0) / K + EPS)
    y = (x * scale) * (1.0 + w)
    tl.store(Y + row * K + col, y, col < K)


def qwen_rms_norm(x, weight, eps=1e-6, *, out=None):
    tensor(x)
    compatible(x, weight)
    epsilon(eps)
    if x.shape[-1] > 16384 or weight.shape != (x.shape[-1],):
        raise ValueError("Qwen RMS requires [K] affine weights and K <= 16384")
    result = output(x, x.shape, out, inputs=(weight,))
    with torch.cuda.device(x.device):
        _qwen_rms[(x.numel() // x.shape[-1],)](x, weight, result, x.shape[-1], eps,
                                             triton.next_power_of_2(x.shape[-1]), enable_fp_fusion=False)
    return result


@triton.jit
def _qwen_affine(X, W, F, Y, K: tl.constexpr, COUNT: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + index, index < COUNT, 0).to(tl.float32)
    w = tl.load(W + index % K, index < COUNT, 0).to(tl.float32)
    factor = tl.load(F + index // K, index < COUNT, 0)
    y = (x * factor) * (1.0 + w)
    tl.store(Y + index, y, index < COUNT)


def qwen_rms_norm_native_factor(x, weight, eps=1e-6, *, out=None):
    """Keep Torch reduction order; fuse only FP32 affine and final cast."""
    tensor(x)
    compatible(x, weight)
    epsilon(eps)
    if x.ndim < 1 or weight.shape != (x.shape[-1],):
        raise ValueError("Qwen RMS requires [K] affine weights")
    result = output(x, x.shape, out, inputs=(weight,))
    with torch.cuda.device(x.device):
        factor = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
        _qwen_affine[(triton.cdiv(x.numel(), 1024),)](x, weight, factor, result,
            x.shape[-1], x.numel(), 1024, enable_fp_fusion=False)
    return result
