"""Specialized Triton projection and zero-state GDN for the 51-token Sys0 expert."""

import math
from functools import cache

import torch
import triton
import triton.language as tl


# U projection derived from FLA 0.5.2 wy_fast.py; Copyright (c) 2023-2026,
# Songlin Yang, Yu Zhang, Zhiyuan Li. MIT license; see skills/vla-inference-optimizer/LICENSES/MIT-FLA.txt.
@triton.jit
def _reweight_values(v, beta, weights, u):
    h = tl.program_id(0)
    t = tl.arange(0, 64)
    a = tl.arange(0, 64)
    d = tl.arange(0, 64)
    b = tl.load(beta + h + t * 16, t < 51, 0)
    matrix = tl.load(weights + h * 64 + t[:, None] * 1024 + a[None, :], t[:, None] < 51, 0)
    for j in range(2):
        col = j * 64 + d
        p = h * 128 + t[:, None] * 2048 + col[None, :]
        val = tl.load(v + p, t[:, None] < 51, 0)
        vb = (val * b[:, None]).to(val.dtype)
        value = tl.dot(matrix, vb, allow_tf32=False)
        tl.store(u + p, value.to(u.dtype.element_ty), t[:, None] < 51)


def _u_only(k, v, g, beta):
    from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_kkt_solve_kernel

    # Same native allocation, fused solve and tuning dispatch as BT=64 intra.
    matrix = torch.zeros((1, 51, 16, 64), device=k.device, dtype=k.dtype)
    chunk_gated_delta_rule_fwd_kkt_solve_kernel[(1, 16)](
        k=k,
        g=g,
        beta=beta,
        A=matrix,
        cu_seqlens=None,
        chunk_indices=None,
        T=51,
        H=16,
        HV=16,
        K=128,
        BT=64,
        BC=16,
    )
    u = torch.empty_like(v)
    _reweight_values[(16,)](v, beta, matrix, u, num_warps=4, num_stages=3)
    return u


@cache
def _zero_state(device, dtype):
    # Read-only, fixed zero initial state; retained for every captured graph's life.
    return torch.zeros((1, 1, 16, 128, 128), device=device, dtype=dtype)


def single_chunk_gdn(
    q,
    k,
    v,
    g,
    beta,
    *,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    **kwargs,
):
    """Evaluate one chunk with the native FLA solve, normalization and output kernel."""
    shape = (1, 51, 16, 128)
    if not (
        tuple(q.shape) == shape
        and q.is_cuda
        and q.dtype == torch.bfloat16
        and torch.__version__ == "2.7.1+cu128"
        and triton.__version__ == "3.3.1"
        and torch.cuda.get_device_capability(q.device) == (12, 0)
        and not torch.is_grad_enabled()
        and initial_state is None
        and not output_final_state
        and not kwargs
    ):
        raise ValueError("Single-chunk GDN requires the zero-state inference Sys0 AE51 contract")
    for x, expected, dtype in (
        (k, shape, q.dtype),
        (v, shape, q.dtype),
        (g, shape[:-1], torch.float32),
        (beta, shape[:-1], q.dtype),
    ):
        if tuple(x.shape) != expected or x.dtype != dtype or x.device != q.device:
            raise ValueError("Single-chunk GDN secondary input mismatch")
    from fla.modules.l2norm import l2norm_fwd
    from fla.ops.common.chunk_o import chunk_fwd_o
    from fla.ops.utils import chunk_local_cumsum
    from fla.ops.utils.constant import RCP_LN2

    q, k, v, g, beta = [x.contiguous() for x in (q, k, v, g, beta)]
    if use_qk_l2norm_in_kernel:
        q, k = l2norm_fwd(q)[0], l2norm_fwd(k)[0]
    gates = chunk_local_cumsum(g, chunk_size=64, scale=RCP_LN2)
    u = _u_only(k, v, gates, beta)
    # T=51 fits one native chunk. Its entering state is zero and u - W@0 = u;
    # the outgoing state has no consumer. Keep the native output kernel and h=0.
    h = _zero_state(q.device, q.dtype)
    return chunk_fwd_o(q=q, k=k, v=u, h=h, g=gates, scale=1 / math.sqrt(128), chunk_size=64), None


@triton.jit
def _project(inputs, query_weight, key_weight, value_weight, query, key, value):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    group = tl.program_id(1)
    col = group * 64 + tl.arange(0, 64)
    channels = tl.arange(0, 64)
    if group < 64:
        weight = query_weight
        output = query
        width = 4096
    elif group < 72:
        col -= 4096
        weight = key_weight
        output = key
        width = 512
    else:
        col -= 4608
        weight = value_weight
        output = value
        width = 512
    acc = tl.zeros((16, 64), tl.float32)
    for block in range(16):
        offset = block * 64 + channels
        x = tl.load(inputs + row[:, None] * 1024 + offset[None, :], row[:, None] < 51, 0)
        w = tl.load(weight + col[None, :] * 1024 + offset[:, None])
        acc = tl.dot(x, w, acc)
    tl.store(output + row[:, None] * width + col[None, :], acc, row[:, None] < 51)


def packed_qkv(x, query, key, value):
    """Use the device, dtype and batch geometry checked at capture."""
    if (
        x.shape != (1, 51, 1024)
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or query.shape != (4096, 1024)
        or key.shape != value.shape
        or key.shape != (512, 1024)
        or any(
            w.dtype != x.dtype or w.device != x.device or not w.is_contiguous() for w in (query, key, value)
        )
    ):
        raise ValueError("Packed Q/K/V requires contiguous batch-one Sys0 BF16 projections")
    outputs = tuple(torch.empty((1, 51, n), device=x.device, dtype=x.dtype) for n in (4096, 512, 512))
    _project[(4, 80)](x, query, key, value, *outputs, num_warps=4, num_stages=3, enable_fp_fusion=False)
    return outputs
