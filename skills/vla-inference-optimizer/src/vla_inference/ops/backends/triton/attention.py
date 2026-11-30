# Copyright 2026 Limx Dynamics
# SPDX-License-Identifier: Apache-2.0
# Modified: exact masked zeros, empty-row behavior, dynamic length contracts.
# See THIRD_PARTY_NOTICES.md and LICENSES/Apache-2.0.txt.

import torch
import triton
import triton.language as tl

from ._checks import output, tensor


@triton.jit
def _softmax(X, Y, VALID, PREFIX: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = tl.minimum(tl.maximum(tl.load(VALID), 0), PREFIX)
    allowed = (col < N) & ((col < valid) | (col >= PREFIX))
    x = tl.load(X + row * N + col, allowed, -float("inf")).to(tl.float32)
    maximum = tl.max(x, 0)
    maximum = tl.where(maximum == -float("inf"), 0., maximum)
    value = tl.where(allowed, tl.exp(x - maximum), 0.)
    denominator = tl.sum(value, 0)
    value = value / tl.where(denominator > 0., denominator, 1.)
    tl.store(Y + row * N + col, value, col < N)


def masked_softmax(logits, valid_prefix_length, *, prefix_capacity=None, out=None):
    """Softmax [rows, allocated_prefix + suffix]. All suffix columns are valid.

    A device int32 scalar changes logical prefix length without recapture.
    Clamps length to [0,prefix_capacity]; returns zero for a fully masked row.
    Caller must provide finite logits on allowed positions.
    """
    tensor(logits, ndim=2)
    tensor(valid_prefix_length, dtypes=(torch.int32,))
    if valid_prefix_length.numel() != 1 or valid_prefix_length.device != logits.device:
        raise ValueError("valid prefix length must be a device int32 scalar")
    n = logits.shape[1]
    prefix_capacity = n if prefix_capacity is None else prefix_capacity
    if type(prefix_capacity) is not int or not 0 <= prefix_capacity <= n or n > 16384:
        raise ValueError("require 0 <= prefix_capacity <= N <= 16384")
    y = output(logits, logits.shape, out, inputs=(valid_prefix_length,))
    with torch.cuda.device(logits.device):
        _softmax[(logits.shape[0],)](logits, y, valid_prefix_length,
                                   prefix_capacity, n, triton.next_power_of_2(n))
    return y
