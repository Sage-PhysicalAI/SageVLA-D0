# Copyright 2026 Limx Dynamics
# SPDX-License-Identifier: Apache-2.0
# Modified: strict dtype/shape checking, caller-owned output, bounded feature tiles.
# See THIRD_PARTY_NOTICES.md and LICENSES/Apache-2.0.txt.

import torch
import triton
import triton.language as tl

from ._checks import compatible, output, tensor


@triton.jit
def _concat(S, F, A, P, Y, TS: tl.constexpr, TF: tl.constexpr, TA: tl.constexpr,
            D: tl.constexpr, POS: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    total: tl.constexpr = TS + TF + TA
    batch = token // total
    t = token % total
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if t < TS:
        value = tl.load(S + (batch * TS + t) * D + col, col < D, 0).to(tl.float32)
    elif t < TS + TF:
        value = tl.load(F + (t - TS) * D + col, col < D, 0).to(tl.float32)
    else:
        action = t - TS - TF
        value = tl.load(A + (batch * TA + action) * D + col, col < D, 0).to(tl.float32)
        if POS:
            position = tl.load(P + action * D + col, col < D, 0)
            value = value.to(tl.float32) + position.to(tl.float32)
    tl.store(Y + token * D + col, value, col < D)


def concat_position(state, future, action, position=None, *, out=None):
    """cat([state[B,Ts,D], broadcast(future[Tf,D]), action[B,Ta,D]+pos],1).

    Position indices start at zero for ACTION tokens only, not the concatenation.
    Inputs must be nonempty, contiguous and share dtype/device. No silent casting.
    """
    tensor(state, ndim=3)
    tensor(future, ndim=2)
    tensor(action, ndim=3)
    compatible(state, future, action, position)
    b, ts, d = state.shape
    if future.shape[1] != d or action.shape[0] != b or action.shape[2] != d:
        raise ValueError("batch/feature shape mismatch")
    if position is not None and (position.ndim != 2 or
                                 position.shape[1] != d or position.shape[0] < action.shape[1]):
        raise ValueError("position must cover all action tokens with shape [>=Ta,D]")
    ta, tf = action.shape[1], future.shape[0]
    y = output(state, (b, ts + tf + ta, d), out, inputs=(future, action, position))
    with torch.cuda.device(state.device):
        _concat[(b * (ts + tf + ta), triton.cdiv(d, 256))](
            state, future, action, position, y, ts, tf, ta, d, position is not None, 256)
    return y
