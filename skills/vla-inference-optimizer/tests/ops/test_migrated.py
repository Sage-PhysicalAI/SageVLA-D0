"""GPU parity tests skip honestly when CUDA is unavailable."""

import pytest
import torch

from vla_inference.ops.reference import fusions as ref
from vla_inference.ops.transforms import compose_affine, fold_rms_scale, interleave_rope_weight, pack_gate_up


def test_weight_transforms_and_literal_scale_convention():
    gate = torch.arange(12.).reshape(3, 4)
    up = -gate
    packed = pack_gate_up(gate, up)
    torch.testing.assert_close(packed[:, 0::2], gate)
    torch.testing.assert_close(packed[:, 1::2], up)
    gamma = torch.tensor([0., 1., 2.])
    torch.testing.assert_close(fold_rms_scale(gate, gamma, offset=1), gate * (1 + gamma[:, None]))
    torch.testing.assert_close(interleave_rope_weight(gate, 1, 4), gate[:, [0, 2, 1, 3]])
    with pytest.raises(ValueError):
        pack_gate_up(gate, up.T)
    with pytest.raises(ValueError):
        fold_rms_scale(gate, gamma[:2])


def test_affine_composition_preserves_bias_and_order():
    torch.manual_seed(21)
    x, w1, b1, w2, b2 = (torch.randn(*shape) for shape in ((7, 3), (3, 5), (5,), (5, 2), (2,)))
    w, b = compose_affine(w1, b1, w2, b2)
    torch.testing.assert_close(x @ w + b, (x @ w1 + b1) @ w2 + b2)


def test_reference_masks_and_empty_row_contract():
    x = torch.tensor([[1., 2., 3., 4., 5.]])
    y = ref.masked_softmax(x, torch.tensor(1), prefix_capacity=3)
    assert y[0, 1:3].eq(0).all()
    torch.testing.assert_close(y.sum(), torch.tensor(1.))
    assert ref.masked_softmax(x, torch.tensor(0)).eq(0).all()


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


@CUDA
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 33), (50, 1024), (513, 1152)])
@pytest.mark.parametrize("kind", ["rms", "layer"])
def test_norm_affine_residual_and_rowwise_style(dtype, shape, kind):
    from vla_inference.ops.backends.triton.norm import normalize
    from vla_inference.ops.reference.norm import layer_norm, rms_norm

    torch.manual_seed(1)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    r = torch.randn_like(x)
    scale, shift = torch.randn_like(x), torch.randn_like(x)
    y, summed = normalize(x, kind=kind, residual=r, scale=scale, shift=shift)
    expected_sum = x + r
    expected = ref.adaptive_norm(expected_sum, scale, shift, kind=kind)
    torch.testing.assert_close(summed, expected_sum, atol=0, rtol=0)
    torch.testing.assert_close(y, expected, atol=.04 if dtype == torch.bfloat16 else .003, rtol=.02)
    w, b = torch.randn(shape[-1], device="cuda", dtype=dtype), torch.randn(shape[-1], device="cuda", dtype=dtype)
    eps = 1e-5
    actual = normalize(x, w, b, kind=kind, eps=eps)
    oracle = layer_norm(x, w, b, eps) if kind == "layer" else (rms_norm(x.float(), w.float(), eps) + b.float()).to(dtype)
    torch.testing.assert_close(actual, oracle, atol=.04 if dtype == torch.bfloat16 else .003, rtol=.02)


@CUDA
@pytest.mark.parametrize("split", [1, 2, 4])
@pytest.mark.parametrize("activation", ["none", "silu", "gelu_tanh"])
def test_gemm_tail_epilogue_split(split, activation):
    from vla_inference.ops.backends.triton.linear import linear

    torch.manual_seed(2)
    x = torch.randn(17, 65, device="cuda", dtype=torch.float16) * .2
    w = torch.randn(65, 49, device="cuda", dtype=x.dtype) * .2
    bias = torch.randn(49, device="cuda", dtype=x.dtype)
    r = torch.randn(17, 49, device="cuda", dtype=x.dtype)
    gate = torch.randn(17, 49, device="cuda", dtype=x.dtype)
    factor = torch.rand(17, device="cuda")
    y = linear(x, w, bias, residual=r, gate=gate, row_scale=factor,
               activation=activation, split_k=split)
    expected = ref.linear_epilogue(x, w, bias, residual=r, gate=gate,
                                  row_scale=factor, activation=activation)
    torch.testing.assert_close(y, expected, atol=.003, rtol=.005)
    with pytest.raises(ValueError, match="weight"):
        linear(x, w.T.contiguous())


@CUDA
@pytest.mark.parametrize("activation", ["gelu_tanh", "silu"])
def test_packed_gate_and_norm_gemm(activation):
    from vla_inference.ops.backends.triton.gated_mlp import packed_gate_up
    from vla_inference.ops.backends.triton.linear import rms_norm_linear

    torch.manual_seed(3)
    x = torch.randn(19, 65, device="cuda", dtype=torch.float16) * .2
    gate = torch.randn(65, 47, device="cuda", dtype=x.dtype) * .2
    packed = pack_gate_up(gate, -gate)
    torch.testing.assert_close(packed_gate_up(x, packed, activation=activation),
                               ref.packed_gate_up(x, packed, activation=activation), atol=.003, rtol=.005)
    actual = rms_norm_linear(x, gate)
    factor = torch.rsqrt(x.float().square().mean(-1) + 1e-6)
    torch.testing.assert_close(actual, ref.linear_epilogue(x, gate, row_scale=factor), atol=.003, rtol=.005)


@CUDA
@pytest.mark.parametrize("heads", [(4, 1), (4, 2), (2, 2)])
def test_projection_rope_gqa(heads):
    from vla_inference.ops.backends.triton.rope import qkv_rope

    torch.manual_seed(4)
    hq, hk = heads
    x = torch.randn(17, 65, device="cuda", dtype=torch.float16) * .2
    w = torch.randn(65, (hq + 2 * hk) * 32, device="cuda", dtype=x.dtype) * .2
    angle = torch.randn(17, 16, device="cuda")
    kwargs = dict(q_heads=hq, kv_heads=hk, head_dim=32)
    actual = qkv_rope(x, w, angle.cos(), angle.sin(), **kwargs)
    expected = ref.qkv_rope(x, w, angle.cos(), angle.sin(), **kwargs)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=.002, rtol=.005)


@CUDA
def test_dynamic_mask_position_output_ownership_and_graph_replay():
    from vla_inference.ops.backends.triton.attention import masked_softmax
    from vla_inference.ops.backends.triton.position import concat_position
    from vla_inference.runtime.cuda_graph import CudaGraphRunner

    x = torch.randn(17, 137, device="cuda", dtype=torch.bfloat16)
    valid = torch.tensor(5, device="cuda", dtype=torch.int32)
    runner = CudaGraphRunner(lambda x, valid: masked_softmax(x, valid, prefix_capacity=128),
                             {"x": x, "valid": valid})
    first = runner(x=x, valid=valid)
    saved = first.clone()
    valid.fill_(127)
    second = runner(x=x, valid=valid)
    torch.testing.assert_close(first, saved)
    torch.testing.assert_close(second, ref.masked_softmax(x, valid, prefix_capacity=128), atol=.002, rtol=.02)
    valid.zero_()
    assert masked_softmax(x, valid).eq(0).all()
    state = torch.randn(2, 1, 1031, device="cuda", dtype=x.dtype)
    future = torch.randn(3, 1031, device="cuda", dtype=x.dtype)
    action = torch.randn(2, 5, 1031, device="cuda", dtype=x.dtype)
    pos = torch.randn(5, 1031, device="cuda", dtype=x.dtype)
    y = concat_position(state, future, action, pos)
    torch.testing.assert_close(y, ref.concat_position(state, future, action, pos), atol=0, rtol=0)
    with pytest.raises(ValueError, match="share storage"):
        masked_softmax(x, valid, out=x)


@CUDA
def test_patch_embed_and_image_layout():
    from vla_inference.ops.backends.triton.vision import patch_embed

    torch.manual_seed(11)
    images = torch.randn(2, 8, 12, 3, device="cuda", dtype=torch.float16)
    conv_weight = torch.randn(37, 3, 4, 4, device="cuda", dtype=images.dtype) * .1
    weight = conv_weight.permute(2, 3, 1, 0).reshape(48, 37).contiguous()
    bias = torch.randn(37, device="cuda", dtype=images.dtype)
    position = torch.randn(6, 37, device="cuda", dtype=images.dtype)
    y = patch_embed(images, weight, bias, position, patch_size=4)
    expected = torch.nn.functional.conv2d(images.float().permute(0, 3, 1, 2),
                                           conv_weight.float(), bias.float(), stride=4)
    expected = (expected.flatten(2).transpose(1, 2) + position.float()).to(images.dtype)
    torch.testing.assert_close(y, expected, atol=.004, rtol=.005)
