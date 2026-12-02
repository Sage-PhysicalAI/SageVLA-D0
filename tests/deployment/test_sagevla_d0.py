import json

import numpy as np
import pytest
import torch

from deployment.protocol import HORIZON, history_times, target_times
from deployment.serve import PolicyService
from lerobot.datasets.sagevla_d0.episodes import digest
from lerobot.policies.sagevla_d0.checkpoint import FORMAT, InferenceAssets, _average
from lerobot.policies.sagevla_d0.hand_layout import HAND_LAYOUTS
from lerobot.policies.sagevla_d0.inference import SageVLAD0Inference
from lerobot.policies.sagevla_d0.sys0 import SageVLAD0Sys0


@pytest.mark.parametrize("hand", ["revo2", "wuji"])
def test_arm_slots_reject_reordered_pose_before_loading_weights(hand):
    layout = HAND_LAYOUTS[hand].identity()
    slots = layout["arm_slots"]
    slots[0], slots[1] = slots[1], slots[0]
    config = {**layout, "cameras": ["first", "second", "third"], "prompt": "Move"}
    with pytest.raises(ValueError, match="Configured arm_slots"):
        SageVLAD0Inference(config, "cpu")


class Policy:
    cameras = ("camera_1", "camera_2", "camera_3")
    identity = {"step": 1}

    def __init__(self, hand_dim):
        self.hand_dim = hand_dim
        self.caches = []

    def infer_sys1(self, images, pose, hand, observed):
        return observed, np.zeros((HORIZON, self.hand_dim), np.float32)

    def infer_sys0(self, cache, poses, wrench, decision):
        self.caches.append(cache)
        return poses, wrench


@pytest.mark.parametrize("hand_dim", [6, 20])
def test_grouped_cache_and_owner(monkeypatch, hand_dim):
    tick = [1_000_000_000]
    monkeypatch.setattr("deployment.serve.time.monotonic_ns", lambda: tick[0])
    policy = Policy(hand_dim)
    service = PolicyService(policy)
    owner, worker = object(), object()
    pose = np.array([0, 0, 0, 1, 0, 0, 0], np.float32)
    images = [np.zeros((4, 4, 3), np.uint8)] * 3
    session = service.handle({"op": "open"}, owner)["session"]

    def sys1(group):
        return service.handle(
            {
                "op": "sys1",
                "session": session,
                "group": group,
                "observation_ns": tick[0],
                "image_ns": tick[0],
                "images": images,
                "pose": pose,
                "hand": np.zeros(hand_dim),
            },
            worker,
        )

    def request(slot):
        return {
            "op": "sys0",
            "session": session,
            "slot": slot,
            "observation_ns": tick[0],
            "history_times_ns": history_times(tick[0]),
            "poses": np.tile(pose, (HORIZON, 1)),
            "wrench": np.zeros((HORIZON, 6)),
        }

    with pytest.raises(ValueError, match="already has"):
        service.handle({"op": "open"}, worker)
    bootstrap = sys1(-1)
    assert bootstrap["hand_actions"].shape == (HORIZON, hand_dim)
    np.testing.assert_array_equal(bootstrap["hand_times_ns"], target_times(tick[0], 30))
    start = {"op": "start", "session": session}
    with pytest.raises(ValueError, match="Only the controller"):
        service.handle(start, worker)
    origin = service.handle(start, owner)["origin_ns"]
    tick[0] = origin
    newer = sys1(0)
    for phase in range(4):
        tick[0] = origin + phase * 25_000_000
        response = service.handle(request(phase), worker)
        assert response["group"] == -1
        np.testing.assert_array_equal(response["arm_times_ns"], target_times(tick[0], 120))
    with pytest.raises(ValueError, match="Invalid slot"):
        service.handle(request(3), worker)
    tick[0] = origin + 100_000_000
    assert service.handle(request(4), worker)["group"] == 0
    assert policy.caches == [bootstrap["observation_ns"]] * 4 + [newer["observation_ns"]]
    service.disconnect(owner)
    with pytest.raises(ValueError, match="expired"):
        service.handle(request(5), worker)


def test_sys0_sampler_uses_half_noise_and_two_euler_steps():
    class Velocity:
        def __init__(self):
            self.times = []

        def velocity(self, value, tau, context, metadata):
            self.times.extend(tau.tolist())
            return torch.ones_like(value)

    expert = Velocity()
    result = SageVLAD0Sys0.sample(expert, torch.full((1, 50, 13), 4.0), None, None)
    assert expert.times == [1.0, 0.5]
    torch.testing.assert_close(result, torch.ones_like(result))


def test_average_preserves_saved_buffers_and_rejects_wrong_update_count():
    payload = {
        "step": 2,
        "model": {"param": torch.zeros(1), "buffer": torch.eye(1)},
        "ema": {"updates": 2, "parameters": {"param": torch.ones(1)}},
    }
    weights = _average(payload)
    torch.testing.assert_close(weights["param"], torch.ones(1))
    torch.testing.assert_close(weights["buffer"], torch.eye(1))
    payload["step"] = 3
    with pytest.raises(ValueError, match="EMA update count"):
        _average(payload)


@pytest.mark.parametrize("stage", ["sys0", "joint"])
def test_posttrain_assets_resolve_both_checkpoint_layouts(tmp_path, stage):
    config = {}
    identity = {"stage": stage, "data": {"cameras": ["first", "second", "third"]}, "processor": {}}
    for name in ("sys1_statistics", "sys0_statistics"):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"q01": [0], "q99": [1]}))
        config[name] = path
        identity["data"][name] = digest(path)
    config["qwen"] = tmp_path
    state = {"sys1.layer.weight": torch.tensor([1.0]), "sagevla_d0.layer.weight": torch.tensor([2.0])}
    config[stage] = tmp_path / "model.pt"
    if stage == "sys0":
        config["sys1"] = tmp_path / "student.pt"
        torch.save(
            {
                "format": FORMAT,
                "step": 1,
                "identity": {"stage": "sys1"},
                "model": {"sys1.layer.weight": state["sys1.layer.weight"]},
            },
            config["sys1"],
        )
        identity["assets"] = {"sys1_sha256": digest(config["sys1"])}
        state = {"layer.weight": state["sagevla_d0.layer.weight"]}
    torch.save({"format": FORMAT, "identity": identity, "step": 2, "model": state}, config[stage])
    assets = InferenceAssets.load(config, identity["data"]["cameras"])
    torch.testing.assert_close(assets.sys1["layer.weight"], torch.tensor([1.0]))
    torch.testing.assert_close(assets.sys0["layer.weight"], torch.tensor([2.0]))
    config["sys0_statistics"].write_text("{}")
    with pytest.raises(ValueError, match="Normalization statistics"):
        InferenceAssets.load(config, identity["data"]["cameras"])
