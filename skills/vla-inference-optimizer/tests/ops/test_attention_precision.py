import pytest
import torch

from vla_inference.ops.reference.attention import math_attention_fp32


@pytest.mark.parametrize("boolean", [False, True])
def test_large_logits_gqa_against_double_and_autocast(boolean):
    torch.manual_seed(7)
    q = (torch.randn(1, 4, 7, 16) * 1000).bfloat16().float()
    k, v = (torch.randn(1, 2, 9, 16).bfloat16().float() for _ in range(2))
    mask = torch.ones(1, 1, 7, 9, dtype=torch.bool)
    mask[..., -2:] = False
    if not boolean:
        mask = torch.zeros_like(mask, dtype=torch.float32).masked_fill(~mask, -torch.inf)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = math_attention_fp32(q, k, v, mask, scale=.25)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.double(), k.double().repeat_interleave(2, 1), v.double().repeat_interleave(2, 1),
        attn_mask=mask if boolean else mask.double(), scale=.25)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual.double(), expected, atol=2e-4, rtol=.002)


def test_causality_and_explicit_cached_suffix_mask():
    torch.manual_seed(55)
    q, k, v = (torch.randn(1, 2, 7, 16) for _ in range(3))
    allowed = torch.ones(7, 7, dtype=torch.bool).tril()
    joint = math_attention_fp32(q, k, v, is_causal=True)
    explicit = math_attention_fp32(q, k, v, allowed)
    suffix = math_attention_fp32(q[:, :, 3:], k, v, allowed[3:])
    torch.testing.assert_close(joint, explicit)
    torch.testing.assert_close(suffix, joint[:, :, 3:])
    with pytest.raises(ValueError, match="explicit mask"):
        math_attention_fp32(q, k, v, allowed, is_causal=True)
    with pytest.raises(ValueError, match="mask"):
        math_attention_fp32(q, k, v, torch.zeros(8, 8))
