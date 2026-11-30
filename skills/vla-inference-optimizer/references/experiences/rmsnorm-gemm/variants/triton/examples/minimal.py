"""CPU algebra demonstration; does not execute or validate a Triton kernel."""

import json

import torch


def mathematical_case():
    torch.manual_seed(0)
    x = torch.randn(7, 16, dtype=torch.float64)
    gamma = torch.randn(16, dtype=torch.float64)
    weight = torch.randn(16, 11, dtype=torch.float64)
    bias = torch.randn(11, dtype=torch.float64)
    factor = torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    reference = ((x * factor) * gamma) @ weight + bias
    candidate = (x @ (gamma[:, None] * weight)) * factor + bias
    error = float((reference - candidate).abs().max())
    return {"kind": "cpu_mathematical_example", "gpu_validation": "not_run",
            "max_abs": error, "passed": bool(torch.allclose(reference, candidate,
                                                            atol=1e-12, rtol=1e-12))}


if __name__ == "__main__":
    result = mathematical_case()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
