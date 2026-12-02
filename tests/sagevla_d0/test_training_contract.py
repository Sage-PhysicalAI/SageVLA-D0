"""Regression checks for gradient routing and the two checkpoint layouts."""

import numpy as np
import pytest
import torch
from torch import nn

from lerobot.policies.sagevla_d0 import checkpoint
from lerobot.policies.sagevla_d0.checkpoint import JointEMA
from lerobot.policies.sagevla_d0.hand_layout import HAND_LAYOUTS, validate_layout
from lerobot.policies.sagevla_d0.sampling import RepeatedEpochShard
from lerobot.policies.sagevla_d0.system import TrainingSystem


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))

    def action_loss(self, inputs, target):
        return (inputs.state * self.weight - target).square().mean()

    def rollout(self, inputs):
        return self.weight * inputs.state, self.weight * inputs.tokens


class SageVLAD0Stub(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(3.0))

    def forward(self, actions, cache, *_):
        return self.weight * (actions + cache).sum()


@pytest.mark.parametrize(
    ("stage", "mode", "upstream"),
    [
        ("joint", "full", 6.0),
        ("joint", "ki", 0.0),
        ("sys0", None, 0.0),
    ],
)
def test_sagevla_d0_gradient_routing(stage, mode, upstream):
    sys1 = Student()
    sagevla_d0 = SageVLAD0Stub()
    system = TrainingSystem(sys1, sagevla_d0, stage, mode)
    batch = dict.fromkeys(
        (
            "pixels",
            "grids",
            "tokens",
            "valid",
            "state",
            "action_mask",
            "action",
            "history",
            "target",
            "meta",
            "observation_pose",
            "reference_pose",
            "age",
        ),
        torch.tensor([1.0]),
    )
    losses = system.losses(batch)
    if stage == "joint":
        name, own_loss = next(losses)
        assert name == "sys1"
        own_loss.backward()
        torch.testing.assert_close(sys1.weight.grad, torch.tensor(2.0))
    name, loss = next(losses)
    assert name == "sys0"
    loss.backward()
    if stage == "joint":
        torch.testing.assert_close(sys1.weight.grad, torch.tensor(2.0 + upstream))
    else:
        assert sys1.weight.grad is None
        assert not sys1.weight.requires_grad
    torch.testing.assert_close(sagevla_d0.weight.grad, torch.tensor(4.0))


def test_resume_sampler_suffix_for_eight_ranks():
    for rank in range(8):
        kwargs = {"length": 104, "rank": rank, "world_size": 8, "batch_size": 6, "steps": 7}
        full = list(RepeatedEpochShard(**kwargs))
        tail = list(RepeatedEpochShard(**kwargs, start=3))
        assert tail == full[18:]


def test_weights_only_and_exact_resume(tmp_path):
    device = torch.device("cpu")

    def setup():
        model = nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.9)
        ema = JointEMA(model, 0.99)
        return model, ema, optimizer, scheduler

    def update(model, ema, optimizer, scheduler):
        optimizer.zero_grad(set_to_none=True)
        model(torch.randn(2) + np.random.random()).square().sum().backward()
        optimizer.step()
        scheduler.step()
        ema.update(model)

    model, ema, optimizer, scheduler = setup()
    update(model, ema, optimizer, scheduler)
    identity = {"stage": "sys1"}
    args = (model, ema, optimizer, scheduler)
    local = {"device": device, "identity": identity}
    path = tmp_path / "checkpoint.pt"
    checkpoint.save(path, *args, step=1, save_resume_state=True, **local)
    update(*args)
    resumed = setup()
    assert checkpoint.load(path, *resumed, rank=0, **local) == 1
    update(*resumed)
    for key, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, resumed[0].state_dict()[key], rtol=0, atol=0)
    assert resumed[3].get_last_lr() == scheduler.get_last_lr()
    weights = tmp_path / "weights.pt"
    checkpoint.save(weights, *args, step=2, save_resume_state=False, **local)
    saved = torch.load(weights, weights_only=True)
    assert "resume" not in saved
    assert set(saved["model"]) == set(model.state_dict())
    with pytest.raises(ValueError, match="save_resume_state"):
        checkpoint.load(weights, *resumed, rank=0, **local)


def test_failed_checkpoint_save_preserves_published_file(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"previous checkpoint")
    model = nn.Linear(1, 1)

    def fail_after_partial_write(_payload, stream):
        stream.write(b"incomplete checkpoint")
        raise OSError("failed write")

    monkeypatch.setattr(torch, "save", fail_after_partial_write)
    with pytest.raises(OSError, match="failed write"):
        checkpoint.save(
            path,
            model,
            None,
            None,
            None,
            step=1,
            identity={},
            device=torch.device("cpu"),
            save_resume_state=False,
        )
    assert path.read_bytes() == b"previous checkpoint"
    assert list(tmp_path.iterdir()) == [path]


def test_layout_rejects_measured_dimension_and_checkpoint_mismatch():
    hand = HAND_LAYOUTS["wuji"]
    with pytest.raises(ValueError, match="20 finite wuji positions"):
        hand.to_radians(np.zeros(6))
    with pytest.raises(ValueError, match="Configured hand differs"):
        validate_layout(HAND_LAYOUTS["revo2"].identity(), **hand.identity())


def test_wuji_warm_start_takes_the_left_arm_projection():
    from torch import nn

    from lerobot.policies.sagevla_d0.sys0 import SageVLAD0

    model = SageVLAD0.__new__(SageVLAD0)
    nn.Module.__init__(model)
    model.sys0 = nn.Module()
    model.sys0.expert = nn.Linear(1, 1)
    model.sys0.time_in = nn.Linear(2, 1)
    model.sys0.time_out = nn.Linear(1, 1)
    model.sys0.state_in = nn.Linear(13, 1)
    model.sys0.state_out = nn.Linear(1, 13)
    model.arm_slots = HAND_LAYOUTS["wuji"].arm_slots
    model.action_low = model.pose_low = torch.zeros(7, dtype=torch.float64)
    model.action_span = model.pose_span = torch.ones(7, dtype=torch.float64)
    projection = torch.arange(98, dtype=torch.float32)
    student = {
        "model.action_in_proj.weight": projection[None],
        "model.action_in_proj.bias": torch.zeros(1),
        "model.action_out_proj.weight": projection[:, None],
        "model.action_out_proj.bias": projection,
    }
    for module, prefix in (
        (model.sys0.expert, "model.qwen3_5_with_expert.action_expert"),
        (model.sys0.time_in, "model.action_time_mlp_in"),
        (model.sys0.time_out, "model.action_time_mlp_out"),
    ):
        student.update({f"{prefix}.{name}": value for name, value in module.state_dict().items()})

    model.initialize_expert(student)

    expected = projection[16:23]
    torch.testing.assert_close(model.sys0.state_in.weight[0, :7], expected)
    torch.testing.assert_close(model.sys0.state_out.weight[:7, 0], expected)
    torch.testing.assert_close(model.sys0.state_out.bias[:7], expected)
