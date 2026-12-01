import pytest
import torch

from vla_inference.ops.reference.gated_mlp import gated_mlp
from vla_inference.ops.reference.linear import linear
from vla_inference.ops.reference.norm import layer_norm, rms_norm
from vla_inference.ops.reference.rope import rope_interleaved


def test_reference_norms_and_weight_orientation():
    x = torch.tensor([[3.0, 4.0], [0.0, 0.0]])
    assert torch.isfinite(rms_norm(x)).all()
    assert torch.allclose(layer_norm(x).mean(-1), torch.zeros(2), atol=1e-6)
    weight = torch.tensor([[1.0], [2.0]])
    assert torch.equal(linear(x, weight), torch.tensor([[11.0], [0.0]]))


def test_rope_known_quarter_turn_and_activation_distinction():
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    assert torch.equal(rope_interleaved(x, torch.zeros(2), torch.ones(2)),
                       torch.tensor([[-2.0, 1.0, -4.0, 3.0]]))
    with pytest.raises(ValueError, match="even"):
        rope_interleaved(torch.ones(3), torch.ones(1), torch.zeros(1))
    value = torch.tensor([[-1.0, 2.0]])
    weight = torch.eye(2)
    assert not torch.allclose(gated_mlp(value, weight, weight, weight, "silu"),
                              gated_mlp(value, weight, weight, weight, "gelu_tanh"))
