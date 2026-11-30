from dataclasses import replace

import pytest

from vla_inference.ops.recipes.revo2.dispatch import NATIVE, NORM, _registry, _validate_arguments
from vla_inference.ops.contracts import OperatorCase


def test_force_recipe_does_not_expand_to_base_or_other_compilers():
    case = OperatorCase("linear", "ae_force", (1, 110, 3072), "bfloat16", device="cuda:0",
                        architecture="sm120", compiler="triton3.3.1", numerics=NATIVE)
    assert _registry.select(case, backend="triton", name="revo2_down16")
    for wrong in (replace(case, component="ae"), replace(case, shape=(1, 100, 3072)),
                  replace(case, compiler="triton3.4"), replace(case, numerics=None)):
        with pytest.raises(ValueError, match="does not support"):
            _registry.select(wrong, backend="triton", name="revo2_down16")


def test_mlp_ae_and_vlm_are_not_interchangeable():
    case = OperatorCase("gated_mlp", "ae", (1, 100, 1024), "bfloat16", device="cuda:0",
                        architecture="sm120", compiler="triton3.3.1", numerics=NATIVE)
    assert _registry.select(case, backend="triton", name="revo2_dual_mlp")
    with pytest.raises(ValueError, match="does not support"):
        _registry.select(replace(case, component="vlm"), backend="triton", name="revo2_dual_mlp")


def test_norm_support_requires_real_strides_and_native_reduction():
    case = OperatorCase("rmsnorm", "ae", (1, 100, 8, 256), "bfloat16",
        layout="last-dim-contiguous", device="cuda:0", architecture="sm120",
        compiler="triton3.3.1", numerics=NORM, strides=(409600, 4096, 512, 1))
    assert _registry.select(case, backend="triton", name="revo2_exact_rms")
    for wrong in (replace(case, strides=(0, 0, 0, 1)), replace(case, numerics=NATIVE),
                  replace(case, component="vlm"), replace(case, strides=(1, 1, 1, 2))):
        with pytest.raises(ValueError):
            _registry.select(wrong, backend="triton", name="revo2_exact_rms")


def test_secondary_arguments_fail_before_unsafe_kernel_reads():
    torch = pytest.importorskip("torch")
    x = torch.empty((1, 100, 1024), dtype=torch.bfloat16)
    for args in ((torch.empty(256), 1e-6), (torch.empty(1024), -1),
                 (torch.empty(1024, dtype=torch.float64), 1e-6)):
        with pytest.raises(ValueError):
            _validate_arguments("exact_rms", x, args, {})
    with pytest.raises(ValueError):
        _validate_arguments("dual_mlp", x, (torch.empty(3072, 1024), torch.empty(3072, 1024)), {})


@pytest.mark.parametrize("shape", [(), (1024,), (2, 100, 1024), (1, 100, 1, 1024)])
def test_gemm_rejects_unsupported_rank_or_batch(shape):
    with pytest.raises(ValueError):
        case = OperatorCase("gated_mlp", "ae", shape, "bfloat16", device="cuda:0",
                            architecture="sm120", compiler="triton3.3.1", numerics=NATIVE)
        _registry.select(case, backend="triton", name="revo2_dual_mlp")
