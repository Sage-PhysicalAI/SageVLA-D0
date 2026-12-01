import argparse
import importlib.util
from pathlib import Path

import pytest
import torch


def test_all_synthetic_workloads_have_reproducible_reference_outputs():
    path = Path(__file__).resolve().parents[2] / "benchmarks" / "benchmark_ops.py"
    spec = importlib.util.spec_from_file_location("toolkit_benchmark_ops", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for op in module.OPS:
        args = argparse.Namespace(op=op, device="cpu", dtype="float32", backend="reference",
                                  m=3, k=8, n=7, activation="gelu_tanh", split_k=1,
                                  tile=(16,32,32), num_warps=4, num_stages=3,
                                  q_heads=4, kv_heads=2, head_dim=32, patch=4, height=8, width=12)
        baseline, candidate, shapes = module.workload(args)
        assert shapes
        torch.testing.assert_close(baseline(), candidate())


def test_cuda_entrypoints_reject_cpu_before_launch():
    pytest.importorskip("triton")
    from vla_inference.ops.backends.triton.norm import rms_norm
    from vla_inference.ops.backends.triton.linear import linear

    with pytest.raises(ValueError, match="CUDA tensor"):
        rms_norm(torch.ones(2, 3))
    with pytest.raises(ValueError, match="CUDA tensor"):
        linear(torch.ones(2, 3), torch.ones(3, 4))
