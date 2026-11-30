"""CPU affine-composition example; no target model or latency validation."""

import json

import torch


def mathematical_case():
    torch.manual_seed(0)
    x = torch.randn(5, 8, dtype=torch.float64)
    first = torch.randn(8, 12, dtype=torch.float64)
    first_bias = torch.randn(12, dtype=torch.float64)
    second = torch.randn(12, 9, dtype=torch.float64)
    time_bias = torch.randn(9, dtype=torch.float64)
    reference = (x @ first + first_bias) @ second + time_bias
    candidate = x @ (first @ second) + first_bias @ second + time_bias
    return {"kind": "cpu_mathematical_example", "gpu_validation": "not_run",
            "max_abs": float((reference - candidate).abs().max()),
            "passed": bool(torch.allclose(reference, candidate, atol=1e-12, rtol=1e-12))}


if __name__ == "__main__":
    result = mathematical_case()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
