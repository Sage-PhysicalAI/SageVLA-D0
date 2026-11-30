"""Offline NVIDIA codegen is useful without a GPU; it is not execution evidence."""

import pytest


@pytest.mark.parametrize("architecture", [80, 120])
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_offline_codegen(architecture, dtype):
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from vla_inference.ops.backends.triton.attention import _softmax
    from vla_inference.ops.backends.triton.gated_mlp import _packed
    from vla_inference.ops.backends.triton.linear import _gemm, _merge
    from vla_inference.ops.backends.triton.norm import _factor, _norm
    from vla_inference.ops.backends.triton.position import _concat
    from vla_inference.ops.backends.triton.rope import _qkv
    from vla_inference.ops.backends.triton.vision import _patch

    def compile_kernel(fn, constants, pointer_types=None):
        pointer_types = pointer_types or {}
        signature = {name: "constexpr" if name in constants else pointer_types.get(name, "*" + dtype)
                     for name in fn.arg_names}
        compiled = triton.compile(ASTSource(fn, signature, constexprs=constants),
                                  target=GPUTarget("cuda", architecture, 32))
        assert compiled.asm["ptx"] and compiled.asm["cubin"]

    for ln in (False, True):
        compile_kernel(_norm, dict(K=1152, EPS=1e-6, LN=ln, HAS_W=True,
                                   HAS_B=True, HAS_R=True, HAS_STYLE=True,
                                   ROW_STYLE=True, BLOCK=2048))
    compile_kernel(_norm, dict(K=65, EPS=1e-6, LN=False, HAS_W=False,
                               HAS_B=False, HAS_R=False, HAS_STYLE=False,
                               ROW_STYLE=False, BLOCK=128))
    compile_kernel(_factor, dict(K=65, EPS=1e-6, BLOCK=128), {"F": "*fp32"})
    common = dict(M=17, N=49, BIAS=True, RES=True, GATE=True,
                  ROW_GATE=True, FACTOR=True, ACT="gelu_tanh", BM=16, BN=32)
    for split in (1, 4):
        compile_kernel(_gemm, dict(**common, K=65, SPLIT=split, BK=32),
                       {"PART": "*fp32", "F": "*fp32"})
    compile_kernel(_merge, dict(**common, SPLIT=4), {"PART": "*fp32", "F": "*fp32"})
    compile_kernel(_gemm, dict(**{**common, "ROW_GATE": False, "ACT": "silu"},
                              K=65, SPLIT=1, BK=32), {"PART": "*fp32", "F": "*fp32"})
    for act in ("gelu_tanh", "silu"):
        compile_kernel(_packed, dict(M=17, K=65, N=49, ACT=act, BM=16, BN=32, BK=32))
    compile_kernel(_qkv, dict(M=17, K=65, HQ=4, HK=2, D=32, BM=16, BN=32, BK=32),
                   {"C": "*fp32", "S": "*fp32"})
    compile_kernel(_softmax, dict(PREFIX=128, N=137, BLOCK=256), {"VALID": "*i32"})
    compile_kernel(_concat, dict(TS=1, TF=3, TA=5, D=1031, POS=True, BLOCK=256))
    compile_kernel(_patch, dict(B=2, H=8, WID=12, C=3, P=4, N=37,
                                HAS_BIAS=True, HAS_POS=True, BM=16, BN=32, BK=32))
