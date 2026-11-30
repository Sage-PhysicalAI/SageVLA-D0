"""BF16 candidates for Revo2 AE100/110 and prefix358/365/377/383.

Norm follows the inspected Torch2.7.1 FP32 reduction order. GEMM epilogues
retain all native BF16 intermediate casts and disable FP fusion.
See toolkit THIRD_PARTY_NOTICES.md and model-specific experiment evidence.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _down16(X, W, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    kk = tl.arange(0, 64)
    acc = tl.zeros((16, 64), tl.float32)
    for block in range(tl.cdiv(K, 64)):
        k = block * 64 + kk
        x = tl.load(X + rows[:, None] * K + k[None, :], (rows[:, None] < M) & (k[None, :] < K), 0)
        w = tl.load(W + k[:, None] * N + cols[None, :], (k[:, None] < K) & (cols[None, :] < N), 0)
        acc = tl.dot(x, w, acc)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N))


def down16(x, weight):
    """Force-only [110,3072] @ [3072,1024], with model-owned packed weight."""
    assert x.is_contiguous() and x.shape == (1, 110, 3072)
    assert weight.shape == (3072, 1024) and weight.is_contiguous()
    out = torch.empty((1, 110, 1024), device=x.device, dtype=x.dtype)
    _down16[(triton.cdiv(110, 16), triton.cdiv(1024, 64))](
        x, weight, out, 110, 1024, 3072, num_warps=4, num_stages=3
    )
    return out


@triton.jit
def _native_sum_squares(
    X, R, K: tl.constexpr, H: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr, RESIDUAL: tl.constexpr
):
    row = tl.program_id(0)
    lane = tl.arange(0, 32)
    base = row // H * S0 + row % H * S1
    a0 = tl.full((32,), 0, tl.float32)
    a1 = tl.full((32,), 0, tl.float32)
    a2 = tl.full((32,), 0, tl.float32)
    a3 = tl.full((32,), 0, tl.float32)
    # ATen Reduce.cuh uses four accumulators, then ascending warp shuffles.
    for i in range(K // 128):
        j = i * 128 + lane * 4
        x0 = tl.load(X + base + j).to(tl.float32)
        x1 = tl.load(X + base + j + 1).to(tl.float32)
        x2 = tl.load(X + base + j + 2).to(tl.float32)
        x3 = tl.load(X + base + j + 3).to(tl.float32)
        if RESIDUAL:
            x0 = (x0 + tl.load(R + row * K + j).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            x1 = (x1 + tl.load(R + row * K + j + 1).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            x2 = (x2 + tl.load(R + row * K + j + 2).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            x3 = (x3 + tl.load(R + row * K + j + 3).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        a0 += x0 * x0
        a1 += x1 * x1
        a2 += x2 * x2
        a3 += x3 * x3
    total = ((a0 + a1) + a2) + a3
    for offset in tl.static_range(0, 5):
        other = tl.inline_asm_elementwise(
            "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;",
            constraints="=f,f,r",
            args=[total, 1 << offset],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        total = total + other
    return tl.sum(tl.where(lane == 0, total, 0), 0) * (1.0 / K)


@triton.jit
def _rms(
    X,
    W,
    Y,
    R,
    SUM,
    C,
    S,
    K: tl.constexpr,
    H: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    EPS: tl.constexpr,
    RESIDUAL: tl.constexpr,
    ROPE: tl.constexpr,
    L: tl.constexpr,
):
    row = tl.program_id(0)
    mean = _native_sum_squares(X, R, K, H, S0, S1, RESIDUAL)
    factor = tl.rsqrt(mean + EPS)
    d = tl.arange(0, K)
    base = row // H * S0 + row % H * S1
    x = tl.load(X + base + d).to(tl.float32)
    if RESIDUAL:
        x = (x + tl.load(R + row * K + d).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        tl.store(SUM + row * K + d, x)
    w = tl.load(W + d).to(tl.float32)
    y = ((x * factor) * (1.0 + w)).to(tl.bfloat16)
    if ROPE:
        rd = tl.where(d < 32, d + 32, d - 32)
        other = tl.gather(y, tl.maximum(0, rd), 0).to(tl.float32)
        other = tl.where(d < 32, -other, other)
        c = tl.load(C + row // H * 64 + d, d < 64, 0).to(tl.float32)
        s = tl.load(S + row // H * 64 + d, d < 64, 0).to(tl.float32)
        a = (y.to(tl.float32) * c).to(tl.bfloat16).to(tl.float32)
        b = (other * s).to(tl.bfloat16).to(tl.float32)
        y = tl.where(d < 64, a + b, y.to(tl.float32)).to(tl.bfloat16)
        # Match the current rotary output layout [B,H,L,D].
        tl.store(Y + (row % H * L + row // H) * K + d, y)
    else:
        tl.store(Y + row * K + d, y)


def exact_rms(x, weight, eps, residual=None, rope=None, warps=4):
    assert x.shape[0] == 1 and x.shape[-1] in (256, 1024, 2048)
    heads = x.shape[-2] if x.ndim == 4 else 1
    rows, k = x.numel() // x.shape[-1], x.shape[-1]
    s0, s1 = (x.stride(-3), x.stride(-2)) if x.ndim == 4 else (x.stride(-2), 0)
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    summed = torch.empty_like(out) if residual is not None else out
    _rms[(rows,)](
        x,
        weight,
        out,
        or_dummy(x, residual),
        summed,
        x if rope is None else rope[0],
        x if rope is None else rope[1],
        k,
        heads,
        s0,
        s1,
        eps,
        residual is not None,
        rope is not None,
        x.shape[1],
        num_warps=warps,
        enable_fp_fusion=False,
    )
    if rope is not None:
        return out.view(1, heads, x.shape[1], k)
    return (summed, out) if residual is not None else out


def or_dummy(x, value):
    return x if value is None else value


@triton.jit
def _attn_gate(
    X,
    G,
    Y,
    H: tl.constexpr,
    L: tl.constexpr,
    D: tl.constexpr,
    GS: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = i % D
    head = i // D % H
    pos = i // (D * H)
    x = tl.load(X + (head * L + pos) * D + d, i < N, 0).to(tl.float32)
    gate = tl.load(G + pos * GS + head * D + d, i < N, 0).to(tl.float32)
    sig = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-gate)).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + i, x * sig, i < N)


def attention_gate(x, gate):
    # Input x is the contiguous AV output [B,H,L,D].
    b, h, l, d = x.shape
    assert b == 1 and x.is_contiguous()
    out = torch.empty((b, l, h * d), device=x.device, dtype=x.dtype)
    _attn_gate[(triton.cdiv(x.numel(), 256),)](
        x, gate, out, h, l, d, gate.stride(1), x.numel(), 256, enable_fp_fusion=False
    )
    return out


@triton.jit
def _dual(
    X,
    WA,
    WB,
    Y,
    Z,
    D,
    NEG,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    KIND: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.zeros((BM, BN), tl.float32)
    b = tl.zeros((BM, BN), tl.float32)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + rk
        x = tl.load(X + m[:, None] * K + k[None, :], m[:, None] < M, 0)
        wa = tl.load(WA + n[None, :] * K + k[:, None], n[None, :] < N, 0)
        wb = tl.load(WB + n[None, :] * K + k[:, None], n[None, :] < N, 0)
        a = tl.dot(x, wa, a)
        b = tl.dot(x, wb, b)
    a = a.to(tl.bfloat16).to(tl.float32)
    b = b.to(tl.bfloat16).to(tl.float32)
    if KIND == 0:
        act = libdevice.div_rn(a, 1.0 + libdevice.exp(-a)).to(tl.bfloat16).to(tl.float32)
        tl.store(Y + m[:, None] * N + n[None, :], act * b, (m[:, None] < M) & (n[None, :] < N))
    else:
        d = tl.load(D + n, n < N, 0).to(tl.float32)
        neg = tl.load(NEG + n, n < N, 0)
        a += d[None, :]
        g = neg[None, :] * tl.where(a > 20.0, a, libdevice.log1p(libdevice.exp(a)))
        beta = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-b))
        tl.store(Y + m[:, None] * N + n[None, :], g, (m[:, None] < M) & (n[None, :] < N))
        tl.store(Z + m[:, None] * N + n[None, :], beta, (m[:, None] < M) & (n[None, :] < N))


def dual_mlp(x, gate, up, tile=32):
    out = torch.empty((*x.shape[:-1], gate.shape[0]), device=x.device, dtype=x.dtype)
    m, n, k = x.numel() // x.shape[-1], gate.shape[0], x.shape[-1]
    _dual[(triton.cdiv(m, tile), triton.cdiv(n, 64))](
        x,
        gate,
        up,
        out,
        out,
        x,
        x,
        m,
        n,
        k,
        tile,
        64,
        64,
        0,
        num_warps=4,
        num_stages=3,
        enable_fp_fusion=False,
    )
    return out


def dual_ab(x, a, b, dt_bias, neg):
    g = torch.empty((*x.shape[:-1], a.shape[0]), device=x.device, dtype=torch.float32)
    beta = torch.empty_like(g, dtype=x.dtype)
    m, n, k = x.numel() // x.shape[-1], a.shape[0], x.shape[-1]
    _dual[(triton.cdiv(m, 16), triton.cdiv(n, 16))](
        x,
        a,
        b,
        g,
        beta,
        dt_bias,
        neg,
        m,
        n,
        k,
        16,
        16,
        64,
        1,
        num_warps=4,
        num_stages=3,
        enable_fp_fusion=False,
    )
    return g, beta


@triton.jit
def _split_l2(X, Q, K, V, T: tl.constexpr, BT: tl.constexpr):
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.arange(0, 128)
    plane = tl.program_id(1)
    offsets = rows[:, None] // 16 * 6144 + plane * 2048 + rows[:, None] % 16 * 128 + d[None, :]
    x = tl.load(X + offsets, rows[:, None] < T * 16, 0).to(tl.float32)
    if plane < 2:
        rstd = 1 / tl.sqrt(tl.sum(x * x, 1) + 1e-6)
        x = x * rstd[:, None]
    destination = Q
    if plane == 1:
        destination = K
    elif plane == 2:
        destination = V
    tl.store(destination + rows[:, None] * 128 + d[None, :], x, rows[:, None] < T * 16)


def split_l2(mixed):
    from fla.modules.l2norm import l2norm_fwd, l2norm_fwd_kernel

    assert mixed.shape[0] == 1 and mixed.shape[-1] == 6144 and mixed.is_contiguous()
    t = mixed.shape[1]
    assert t in (100, 110)
    q, k, v = [torch.empty((1, t, 16, 128), device=mixed.device, dtype=mixed.dtype) for _ in range(3)]
    plan = next(
        (
            config
            for key, config in l2norm_fwd_kernel.cache.items()
            if tuple(key[:2]) == (128, 1)
            and tuple(key[-3:]) == ("torch.bfloat16", "torch.bfloat16", "torch.float32")
        ),
        None,
    )
    if plan is None or (plan.kwargs.get("BT"), plan.num_warps) not in ((8, 2), (8, 4), (16, 4)):
        from ..dispatch import record_variant
        record_variant("split_l2", "ae", mixed, implementation="native_plan_fallback")
        native = [part.reshape(1, t, 16, 128).contiguous() for part in mixed.split(2048, -1)]
        return l2norm_fwd(native[0])[0], l2norm_fwd(native[1])[0], native[2]
    bt, warps = plan.kwargs["BT"], plan.num_warps
    from ..dispatch import record_variant
    record_variant(f"split_l2_bt{bt}_warps{warps}", "ae", mixed)
    _split_l2[(triton.cdiv(t * 16, bt), 3)](mixed, q, k, v, t, bt, num_warps=warps)
    return q, k, v
