"""Build private indexes and quantile statistics from SageVLA D0 LeRobot episodes."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from lerobot.datasets.utils import load_json
from lerobot.policies.sagevla_d0.hand_layout import HAND_LAYOUTS

from .episodes import (
    GROUP_FORMAT,
    GROUP_TIMING,
    SYS0_NORMALIZATION,
    SYS1_NORMALIZATION,
    TAIL_POLICY,
    NativeEpisodes,
    digest,
)


class QuantileRows:
    """Keep exact per-channel quantiles on disk, with one channel in RAM at a time."""

    def __init__(self, path: Path, capacity: int, width: int):
        self.columns = np.memmap(path, dtype=np.float32, mode="w+", shape=(width, capacity))
        self.size = 0

    def append(self, values: np.ndarray) -> None:
        end = self.size + len(values)
        self.columns[:, self.size : end] = values.T
        self.size = end

    def statistics(self, slots: list[int] | None = None) -> dict:
        quantiles = np.array([np.quantile(column[: self.size], [0.01, 0.99]) for column in self.columns]).T
        if slots is None:
            return {"q01": quantiles[0].tolist(), "q99": quantiles[1].tolist()}
        values = np.zeros((2, 98))
        values[:, slots] = quantiles
        count = np.zeros(98, dtype=np.int64)
        count[slots] = self.size
        return {"q01": values[0].tolist(), "q99": values[1].tolist(), "count": count.tolist()}


def arm_segments(path: Path, max_gap: float) -> list[dict]:
    table = pq.read_table(path, columns=["timestamp", "tcp_pose", "f_ext_tcp_frame"])
    times, poses, wrench = (np.asarray(table[name].to_pylist()) for name in table.column_names)
    if (
        not len(times)
        or poses.shape != (len(times), 7)
        or wrench.shape != (len(times), 6)
        or not np.isfinite(times).all()
        or (np.diff(times) <= 0).any()
    ):
        raise ValueError("Invalid arm timestamps or signal dimensions")
    valid = np.isfinite(poses).all(-1) & np.isfinite(wrench).all(-1)
    valid &= np.linalg.norm(poses[:, 3:], axis=1) > 1e-8
    joined = (np.diff(times) <= max_gap) & valid[:-1] & valid[1:]
    starts = np.flatnonzero(valid & np.r_[True, ~joined])
    ends = np.flatnonzero(valid & np.r_[~joined, True]) + 1
    return [{"lo": int(lo), "hi": int(hi)} for lo, hi in zip(starts, ends, strict=True) if hi - lo > 1]


def collect(reader, episode, active, max_gap, states, actions, targets, anchors, groups) -> dict:
    limit = reader.episodes[episode]["length"]
    skipped = {"sys1": 0, "sys0": 0}
    video_checked = False
    for frame in range(limit):
        try:
            observation = reader.observation(episode, frame)
        except ValueError:
            skipped["sys1"] += 1
            continue
        state = observation["state"][active][None]
        action = reader.actions(episode, frame, observation["pose"])[:, active]
        if not np.isfinite(state).all() or not np.isfinite(action).all():
            raise ValueError(f"Nonfinite state or action in episode {episode}, frame {frame}")
        if not video_checked:
            if len(list(reader.images(episode, frame))) != 3 or not reader.prompt(episode).strip():
                raise ValueError(f"Episode {episode} requires three cameras and a task prompt")
            video_checked = True
        anchors.append([episode, frame])
        states.append(state)
        actions.append(action)
        try:
            target = reader.group(episode, observation, max_gap)["target"]
        except ValueError:
            skipped["sys0"] += 1
            continue
        groups.append([episode, frame])
        targets.append(target.reshape(-1, 13))
    return skipped


def write_json(path: Path, value: dict) -> str:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return digest(path)


def prepare(config: dict, output: Path, max_gap: float = 0.025) -> dict:
    if not np.isfinite(max_gap) or max_gap <= 0:
        raise ValueError("max_gap must be finite and positive")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new preparation directory: {output}")
    data = config["data"]
    if data.get("format", "lerobot_v3") != "lerobot_v3":
        raise ValueError("This preparation command accepts LeRobot v3 datasets")
    root = Path(data["root"]).resolve(strict=True)
    cameras = data["cameras"]
    if len(cameras) != 3 or len(set(cameras)) != 3:
        raise ValueError("Expected three distinct ordered camera keys")
    layout = HAND_LAYOUTS[data.get("hand", "revo2")]
    fixed_hand = data.get("fixed_hand_target_sdk")
    if layout.sdk_limits_rad is None and fixed_hand is not None:
        raise ValueError("A hand layout in radians uses measured hand feedback")
    records = {}
    reader = NativeEpisodes(root, cameras, records, {}, layout, fixed_hand, data.get("task_prompt"))
    frame_count = sum(meta["length"] for meta in reader.episodes.values())
    if not frame_count:
        raise ValueError("Dataset contains no observation frames")
    active = layout.active_slots
    identity = {"cameras": cameras, "fixed_hand_target_sdk": fixed_hand, **layout.identity()}
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"skipped_sys1": 0, "skipped_sys0": 0}
    with TemporaryDirectory(prefix=".sagevla-prepare-", dir=output.parent) as directory:
        scratch = Path(directory)
        ready = scratch / "assets"
        ready.mkdir(mode=0o700)
        states = QuantileRows(scratch / "states", frame_count, len(active))
        actions = QuantileRows(scratch / "actions", 50 * frame_count, len(active))
        targets = QuantileRows(scratch / "targets", 200 * frame_count, 13)
        anchors, groups = [], []
        for episode in sorted(reader.episodes):
            path = root / "high_rate" / f"episode_{episode:06d}" / "arm.parquet"
            records[episode] = {
                "episode": episode,
                "path": path.relative_to(root).as_posix(),
                "sha256": digest(path),
                "segments": arm_segments(path, max_gap),
            }
            reader.episode(episode)
            skipped = collect(reader, episode, active, max_gap, states, actions, targets, anchors, groups)
            report["skipped_sys1"] += skipped["sys1"]
            report["skipped_sys0"] += skipped["sys0"]
        if not groups:
            raise ValueError("No complete four-phase Sys0 windows in the dataset")
        report.update(sys1_anchors=len(anchors), sys0_groups=len(groups))
        hashes = write_assets(ready, identity, records, max_gap, anchors, groups, states, actions, targets)
        prepared_data = {**data, "root": str(root)}
        prepared_data.update({name: str(output / f"{name}.json") for name in hashes})
        write_json(ready / "training.json", {**config, "data": prepared_data})
        if output.exists():
            raise FileExistsError(f"Choose a new preparation directory: {output}")
        ready.rename(output)
    return report


def write_assets(folder, identity, records, max_gap, anchors, groups, states, actions, targets):
    hashes = {}

    def save(name, value):
        hashes[name] = write_json(folder / f"{name}.json", value)

    save("native_index", {"sample_hz": 120, "max_gap": max_gap, "episodes": list(records.values())})
    save("sys1_index", {"identity": identity, "anchors": anchors})
    active = identity["arm_slots"] + identity["hand_slots"]
    save(
        "sys1_statistics",
        {
            "identity": identity,
            "normalization": SYS1_NORMALIZATION,
            "statistics": {
                "observation.state": states.statistics(active),
                "action": actions.statistics(active),
            },
        },
    )
    save(
        "joint_index",
        {
            "format": GROUP_FORMAT,
            "future_policy": TAIL_POLICY,
            "groups": groups,
            "config": GROUP_TIMING,
            "sys1_identity": identity,
            "sys1_index_sha256": hashes["sys1_index"],
            "sys1_statistics_sha256": hashes["sys1_statistics"],
            "source": {"index_sha256": hashes["native_index"]},
        },
    )
    save(
        "sys0_statistics",
        {
            **targets.statistics(),
            "provenance": {
                "mapping": SYS0_NORMALIZATION,
                "dataset": {"force_dim": 6, "index_sha256": hashes["joint_index"]},
            },
        },
    )
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-gap", type=float, default=0.025)
    args = parser.parse_args()
    print(json.dumps(prepare(load_json(args.config), args.output, args.max_gap)), flush=True)


if __name__ == "__main__":
    main()
