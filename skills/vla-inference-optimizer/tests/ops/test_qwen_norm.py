import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shape", [(1, 100, 1024), (1, 110, 1024), (1, 377, 2048)])
def test_qwen_rms_fp32_one_plus_weight(shape):
    from vla_inference.ops.backends.triton.qwen_norm import qwen_rms_norm_native_factor

    generator = torch.Generator(device="cuda").manual_seed(17)
    x = torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(shape[-1], generator=generator, device="cuda", dtype=torch.bfloat16)
    ref = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    ref = (ref * (1 + w.float())).to(x.dtype)
    with torch.inference_mode():
        actual = qwen_rms_norm_native_factor(x, w)
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
