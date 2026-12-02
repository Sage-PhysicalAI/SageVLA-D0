import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from lerobot.datasets.sagevla_d0.dataset import PreparedDataset
from lerobot.datasets.sagevla_d0.episodes import digest
from lerobot.datasets.sagevla_d0.prepare import arm_segments, prepare
from lerobot.datasets.sagevla_d0.video import Sys1VideoReader
from lerobot.policies.sagevla_d0.hand_layout import HAND_LAYOUTS


def write_parquet(path, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path)


def make_episode(root: Path):
    camera_roles = ["camera_a", "camera_b", "camera_c"]
    meta = root / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(
        json.dumps(
            {
                "fps": 30,
                "data_path": "data/{chunk_index}/{file_index}.parquet",
                "video_path": "videos/{video_key}/{chunk_index}/{file_index}.mp4",
            }
        )
    )
    frames = 40
    cameras = {
        f"videos/observation.images.{role}/{field}": [0]
        for role in camera_roles
        for field in ("chunk_index", "file_index", "from_timestamp")
    }
    write_parquet(
        meta / "episodes" / "meta.parquet",
        {
            "episode_index": [0],
            "length": [frames],
            "tasks": [["Example instruction"]],
            "data/chunk_index": [0],
            "data/file_index": [0],
            **cameras,
        },
    )
    counts = frames * 4
    samples = np.arange(counts)
    timestamps = samples / 120
    poses = np.zeros((counts, 7))
    poses[:, 0] = 0.1 * timestamps
    poses[:, 3] = 1
    high_rate = root / "high_rate" / "episode_000000"
    write_parquet(
        high_rate / "arm.parquet",
        {
            "timestamp": timestamps,
            "tcp_pose": poses.tolist(),
            "f_ext_tcp_frame": [[2, 0, 0, 0, 0, 0]] * counts,
        },
    )
    write_parquet(
        high_rate / "hand.parquet", {"timestamp": timestamps, "actual_position": [[500] * 6] * counts}
    )
    write_parquet(
        high_rate / "frame_windows.parquet",
        {
            "resource_type": ["arm"] * frames,
            "frame_index": list(range(frames)),
            "start_timestamp": timestamps[::4],
        },
    )
    write_parquet(
        root / "data" / "0" / "0.parquet",
        {
            "episode_index": [0] * frames,
            "frame_index": list(range(frames)),
            "observation.eef_pose": poses[::4].tolist(),
            "observation.state": [[0] * 7 + [500] * 6] * frames,
        },
    )
    return {"assets": {}, "data": {"root": str(root), "cameras": camera_roles}}


def test_prepare_assets_load_in_both_stages(tmp_path, monkeypatch):
    config = make_episode(tmp_path / "data")
    checked = []

    def image(self, path, stamp, fps):
        checked.append((path, stamp, fps))
        return np.zeros((3, 224, 224))

    monkeypatch.setattr(Sys1VideoReader, "image", image)
    output = tmp_path / "prepared"
    report = prepare(config, output)
    assert report["sys1_anchors"] == 40
    assert 0 < report["sys0_groups"] < report["sys1_anchors"]
    assert len(checked) == 3
    settings = json.loads((output / "training.json").read_text())["data"]
    assert len(PreparedDataset(settings, "sys1", "unused")) == report["sys1_anchors"]
    paired = PreparedDataset(settings, "joint", "unused")
    assert len(paired) == report["sys0_groups"]
    assert paired.sys0_stats.low[7] == 2
    monkeypatch.setattr(
        "lerobot.datasets.sagevla_d0.dataset.ObservationProcessor",
        lambda _: lambda state, *_: {"state": state},
    )
    batch = paired[0]
    assert batch["state"].shape == (98,)
    assert batch["history"].shape == batch["target"].shape == (4, 50, 13)
    assert batch["meta"].shape == (4, 8)
    assert sorted(path.suffix for path in output.iterdir()) == [".json"] * 6
    with pytest.raises(FileExistsError):
        prepare(config, output)


def test_arm_segments_do_not_bridge_a_gap_or_invalid_sample(tmp_path):
    path = tmp_path / "arm.parquet"
    pose = [[0, 0, 0, 1, 0, 0, 0]] * 8
    pose[5] = [0] * 7
    write_parquet(
        path,
        {
            "timestamp": [0, 0.01, 0.02, 1, 1.01, 1.02, 1.03, 1.04],
            "tcp_pose": pose,
            "f_ext_tcp_frame": [[0] * 6] * 8,
        },
    )
    assert arm_segments(path, 0.025) == [{"lo": 0, "hi": 3}, {"lo": 3, "hi": 5}, {"lo": 6, "hi": 8}]


def test_wuji_prepared_episode_keeps_all_measured_joints(tmp_path, monkeypatch):
    layout = HAND_LAYOUTS["wuji"]
    cameras = ["camera_0", "camera_1", "camera_2"]

    def write_json(filename, value):
        path = tmp_path / filename
        path.write_text(json.dumps(value))
        return path

    manifest = write_json(
        "dataset.json",
        {
            "source_fps": 30,
            "hand_unit": "rad",
            "hand_slots": list(layout.hand_slots),
            "episodes": [
                {
                    "episode_index": 0,
                    "length": 30,
                    "tasks": ["Move the object"],
                    "videos": [{"camera": name, "path": f"{name}.mp4", "start": 0} for name in cameras],
                }
            ],
        },
    )
    (tmp_path / "numeric").mkdir()
    hand = np.linspace(-0.2, 0.8, 20, dtype=np.float32)
    pose = np.array([0.4, 0.1, 0.3, 1, 0, 0, 0], np.float32)
    np.savez(
        tmp_path / "numeric/episode_000000.npz",
        frame_times=np.arange(30) / 30,
        arm_times=np.arange(120) / 120,
        hand_times=np.arange(30) / 30,
        arm_pose=np.broadcast_to(pose, (120, 7)),
        wrench=np.zeros((120, 6)),
        hand_actual=np.broadcast_to(hand, (30, 20)),
        target_pose=np.broadcast_to(pose, (30, 7)),
        target_hand=np.broadcast_to(hand + 0.02, (30, 20)),
    )
    identity = {**layout.identity(), "dataset_sha256": digest(manifest)}
    anchors = [[0, 0]]
    index = write_json("sys1_index.json", {"identity": identity, "anchors": anchors})
    stats = {"q01": [-1.0] * 98, "q99": [1.0] * 98, "count": [1] * 98}
    sys1_stats = write_json(
        "sys1_statistics.json",
        {
            "identity": identity,
            "normalization": "masked_q01_q99_no_clip_v1",
            "statistics": {"observation.state": stats, "action": stats},
        },
    )
    timing = {
        "sys1_update_hz": 10,
        "sys0_update_hz": 40,
        "availability_delay": 0.1,
        "sys1_num_steps": 10,
        "phases": 4,
        "schema": "sys1-sys0-joint-four-phase-v1",
    }
    joint = write_json(
        "joint_index.json",
        {"config": timing, "statistics_sha256": digest(sys1_stats), "identity": identity, "groups": anchors},
    )
    sys0_stats = write_json(
        "statistics.json",
        {
            "q01": [-1.0] * 13,
            "q99": [1.0] * 13,
            "provenance": {
                "dataset": {"index_sha256": digest(joint), "force_dim": 6, "source": identity},
                "mapping": "future_shared_q01_q99_no_clip_v1",
            },
        },
    )
    monkeypatch.setattr(
        "lerobot.datasets.sagevla_d0.episodes.Sys1VideoReader.image", lambda *_: torch.zeros(3, 2, 2)
    )

    def processor(_):
        def pack(state, _task, images, active):
            assert len(list(images)) == 3
            mask = torch.zeros(50, 98, dtype=torch.bool)
            mask[:, active] = True
            return {"state": state, "action_mask": mask}

        return pack

    monkeypatch.setattr("lerobot.datasets.sagevla_d0.dataset.ObservationProcessor", processor)
    dataset = PreparedDataset(
        {
            "root": tmp_path,
            "cameras": cameras,
            "hand": "wuji",
            "format": "prepared_npz",
            "sys1_index": index,
            "sys1_statistics": sys1_stats,
            "joint_index": joint,
            "sys0_statistics": sys0_stats,
        },
        "joint",
        "unused",
    )
    sample = dataset[0]
    slots = list(layout.hand_slots)
    assert sample["history"].shape == sample["target"].shape == (4, 50, 13)
    assert sample["action_mask"].sum().item() == 50 * 27
    assert sample["action_mask"][0].nonzero().flatten().tolist() == sorted(layout.active_slots)
    torch.testing.assert_close(
        sample["state"][slots],
        torch.from_numpy(dataset.state_stats.encode(hand, slots)),
    )
    torch.testing.assert_close(
        sample["action"][0, slots], torch.from_numpy(dataset.action_stats.encode(hand + 0.02, slots))
    )
    assert dataset.identity["hand"] == "wuji"
