import subprocess
import sys
from pathlib import Path

import pytest

from vla_inference.ops.contracts import OperatorCase
from vla_inference.ops.dispatch import Implementation, Registry


def test_ae_implementation_does_not_match_vlm_or_unknown_backend():
    registry = Registry()
    implementation = Implementation("ae-short", "triton", "gemm",
                                    lambda case: case.component == "ae" and case.shape[0] <= 64,
                                    lambda x: x)
    registry.register(implementation)
    ae = OperatorCase("gemm", "ae", (50, 128), "bfloat16")
    assert registry.select(ae, backend="triton", name="ae-short") is implementation
    with pytest.raises(ValueError):
        registry.select(OperatorCase("gemm", "vlm", (50, 128), "bfloat16"),
                        backend="triton", name="ae-short")
    with pytest.raises(LookupError):
        registry.select(ae, backend="tilelang", name="ae-short")


def test_base_import_does_not_import_accelerators():
    result = subprocess.run([sys.executable, "-c",
        "import sys; import vla_inference; from vla_inference.ops import dispatch; "
        "from vla_inference.ops.backends.triton.backend import register; "
        "register(dispatch.Registry()); "
        "assert not any(n in sys.modules for n in ('torch', 'triton', 'tilelang'))"],
        cwd=Path(__file__).resolve().parents[2] / "src",
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_registered_triton_candidates_reject_cpu_and_unsupported_metadata():
    from vla_inference.ops.backends.triton.backend import register

    registry = Registry()
    register(registry)
    accepted = OperatorCase("linear", "ae", (50, 1024), "bfloat16", device="cuda:0")
    assert registry.select(accepted, backend="triton", name="linear").validation == "experimental"
    for case in (OperatorCase("linear", "ae", (50, 1024), "bfloat16"),
                 OperatorCase("linear", "ae", (50, 1024), "float32", device="cuda:0"),
                 OperatorCase("linear", "ae", (0, 1024), "bfloat16", device="cuda:0")):
        with pytest.raises(ValueError):
            registry.select(case, backend="triton", name="linear")
