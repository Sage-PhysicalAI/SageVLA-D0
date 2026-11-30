import math

import numpy as np
import pytest

from vla_inference.validation.numerics import compare_outputs
from vla_inference.validation.timing import measure_wall, summarize


def test_numerical_comparison_rejects_broadcast_and_nonfinite():
    with pytest.raises(ValueError, match="shape mismatch"):
        compare_outputs(np.ones((2, 1)), np.ones((2, 2)), atol=1, rtol=1)
    for value in (math.nan, math.inf):
        assert not compare_outputs([value], [value], atol=1, rtol=1)["passed"]
    with pytest.raises(ValueError, match="empty"):
        compare_outputs([], [], atol=1, rtol=1)


def test_numerical_threshold_is_pointwise_not_mean_only():
    assert compare_outputs([100, 0], [101, 0], atol=0, rtol=0.01)["passed"]
    assert not compare_outputs([100, 0], [100, 0.1], atol=0.01, rtol=0.01)["passed"]
    with pytest.raises(ValueError, match="tolerances"):
        compare_outputs([1], [1], atol=-1, rtol=0)


def test_timing_quantiles_and_missing_samples():
    result = summarize([1, 2, 3, 4, 5])
    assert result["p50_ms"] == 3
    assert result["p99_ms"] > result["p95_ms"]
    for values in ([], [0], [math.nan], [-1]):
        with pytest.raises(ValueError):
            summarize(values)


def test_accelerator_measurement_requires_sync():
    with pytest.raises(ValueError, match="synchronization"):
        measure_wall(lambda: None, accelerator=True)
    calls = []
    result = measure_wall(lambda: calls.append("run"), synchronize=lambda: calls.append("sync"),
                          warmups=1, samples=2, accelerator=True)
    assert result["summary"]["count"] == 2
    assert calls == ["run", "sync", "sync", "run", "sync", "sync", "run", "sync"]


def test_tensor_comparison_preserves_float64_and_integer_differences():
    torch = pytest.importorskip('torch')
    for dtype, first, second in ((torch.float64, 1., 1. + 1e-10),
                                 (torch.int64, 2**60, 2**60 + 1)):
        reference, candidate = [torch.tensor([v], dtype=dtype) for v in (first, second)]
        assert not compare_outputs(reference, candidate, atol=0, rtol=0)['passed']
        assert not compare_outputs(reference.numpy(), candidate.numpy(), atol=0, rtol=0)['passed']


def test_complex_outputs_are_not_silently_compared_as_real():
    with pytest.raises(ValueError, match='real'):
        compare_outputs(np.array([1+2j]), np.array([1+3j]), atol=0, rtol=0)


def test_comparison_overflow_fails_with_serializable_statistics():
    import json
    result = compare_outputs([-1e308], [1e308], atol=1e308, rtol=2)
    assert not result['passed']
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match='integer counterpart'):
        compare_outputs(np.array([2**60+1]), np.array([float(2**60)]), atol=0, rtol=0)
