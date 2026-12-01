"""Exercise Triton arithmetic/tail masks on CPU; does NOT validate GPU codegen."""

import json

import torch
import triton

from vla_inference.ops.backends.triton.attention import _softmax
from vla_inference.ops.backends.triton.gated_mlp import _packed
from vla_inference.ops.backends.triton.linear import _gemm, _merge
from vla_inference.ops.backends.triton.norm import _factor, _norm
from vla_inference.ops.backends.triton.position import _concat
from vla_inference.ops.backends.triton.rope import _qkv
from vla_inference.ops.backends.triton.vision import _patch
from vla_inference.ops.reference import fusions as ref
from vla_inference.ops.transforms import pack_gate_up


def main():
    torch.manual_seed(17)
    count = 0
    for k in (33, 1152):
        x, residual, scale, shift = [torch.randn(3, k) for _ in range(4)]
        for ln in (False, True):
            y, summed = torch.empty_like(x), torch.empty_like(x)
            _norm[(3,)](x, None, None, residual, scale, shift, y, summed, k, 1e-6,
                        ln, False, False, True, True, True, triton.next_power_of_2(k))
            torch.testing.assert_close(summed, x + residual)
            expected = ref.adaptive_norm(x + residual, scale, shift, kind="layer" if ln else "rms")
            torch.testing.assert_close(y, expected, atol=2e-5, rtol=2e-5)
            count += 1
        factor = torch.empty(3)
        _factor[(3,)](x, factor, k, 1e-6, triton.next_power_of_2(k))
        torch.testing.assert_close(factor, torch.rsqrt(x.square().mean(-1) + 1e-6))
        count += 1
    m, n, k = 17, 49, 65
    x = torch.randn(m, k, dtype=torch.float16) * .1
    w = torch.randn(k, n, dtype=torch.float16) * .1
    bias = torch.randn(n, dtype=x.dtype)
    residual = torch.randn(m, n, dtype=x.dtype)
    row_gate = torch.randn(m, n, dtype=x.dtype)
    shared_gate = torch.randn(n, dtype=x.dtype)
    factor = torch.rand(m)
    for gate in (row_gate, shared_gate):
        for split in (1, 2, 4):
            for act in ("none", "gelu_tanh", "silu"):
                y = torch.empty(m, n, dtype=x.dtype)
                part = torch.empty(split, m, n)
                flags = (True, True, True, gate.ndim == 2, True, act)
                _gemm[(2, 2, split)](x, w, y, part, bias, residual, gate, factor,
                                     m, n, k, *flags, split, 16, 32, 32)
                if split > 1:
                    _merge[(2, 2)](part, y, bias, residual, gate, factor,
                                   m, n, *flags, split, 16, 32)
                expected = ref.linear_epilogue(x, w, bias, residual=residual, gate=gate,
                                               row_scale=factor, activation=act)
                torch.testing.assert_close(y, expected, atol=.004, rtol=.005)
                count += 1
    packed = pack_gate_up(w, -w)
    for act in ("gelu_tanh", "silu"):
        y = torch.empty(m, n, dtype=x.dtype)
        _packed[(2, 2)](x, packed, y, m, k, n, act, 16, 32, 32)
        torch.testing.assert_close(y, ref.packed_gate_up(x, packed, activation=act), atol=.001, rtol=.005)
        count += 1
    for hq, hk in ((4, 1), (4, 2), (2, 2)):
        d = 32
        weight = torch.randn(k, (hq + 2 * hk) * d, dtype=x.dtype) * .1
        angle = torch.randn(m, d // 2)
        c, s = angle.cos(), angle.sin()
        q, key, v = (torch.empty(m, h, d, dtype=x.dtype) for h in (hq, hk, hk))
        _qkv[(2, (hq + 2 * hk))](x, weight, c, s, q, key, v, m, k, hq, hk, d)
        expected = ref.qkv_rope(x, weight, c, s, q_heads=hq, kv_heads=hk, head_dim=d)
        for a, b in zip((q, key, v), expected):
            torch.testing.assert_close(a, b, atol=.001, rtol=.005)
        count += 1
    logits = torch.randn(3, 137)
    for prefix in (128, 137):
        for length in (-1, 0, 5, 128, 200):
            valid = torch.tensor(length, dtype=torch.int32)
            y = torch.empty_like(logits)
            _softmax[(3,)](logits, y, valid, prefix, 137, 256)
            torch.testing.assert_close(y, ref.masked_softmax(logits, valid, prefix_capacity=prefix))
            count += 1
    for pos in (False, True):
        state = torch.randn(2, 1, 1031)
        future = torch.randn(3, 1031)
        action = torch.randn(2, 5, 1031)
        position = torch.randn(5, 1031)
        y = torch.empty(2, 9, 1031)
        _concat[(18, 5)](state, future, action, position, y, 1, 3, 5, 1031, pos, 256)
        torch.testing.assert_close(y, ref.concat_position(state, future, action, position if pos else None))
        count += 1
    images = torch.randn(2, 8, 12, 3, dtype=torch.float16)
    weight = torch.randn(48, 37, dtype=images.dtype) * .1
    bias = torch.randn(37, dtype=images.dtype)
    position = torch.randn(6, 37, dtype=images.dtype)
    y = torch.empty(2, 6, 37, dtype=images.dtype)
    _patch[(1, 2)](images, weight, bias, position, y, 2, 8, 12, 3, 4, 37, True, True)
    patches = images.reshape(2, 2, 4, 3, 4, 3).permute(0, 1, 3, 2, 4, 5).reshape(2, 6, 48)
    expected = (patches.float() @ weight.float() + bias.float() + position.float()).to(images.dtype)
    torch.testing.assert_close(y, expected, atol=.003, rtol=.005)
    count += 1
    print(json.dumps({"scope": "cpu_triton_interpreter", "arithmetic_cases": count,
                      "gpu_validated": False, "performance_measured": False}))


if __name__ == "__main__":
    main()
