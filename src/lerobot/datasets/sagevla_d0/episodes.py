"""Recorded episode formats and their causal observation and action windows."""

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from lerobot.datasets.utils import load_json
from lerobot.policies.sagevla_d0.hand_layout import HandLayout
from lerobot.policies.sagevla_d0.pose import base_relative_pose, cache_metadata

from .interpolation import interpolate_stream
from .video import Sys1VideoReader

SYS1_NORMALIZATION = "masked_q01_q99_no_clip_v1"
SYS0_NORMALIZATION = "future_shared_q01_q99_no_clip_v1"
GROUP_FORMAT = "sys1-sys0-base-quantile-grouped-index-v5"
TAIL_POLICY = "repeat_last_observation"
GROUP_TIMING = {
    "sys1_update_hz": 10,
    "sys0_update_hz": 40,
    "availability_delay": 0.1,
    "sys1_num_steps": 10,
    "phases": 4,
    "schema": "sys1-sys0-joint-four-phase-v1",
}

PHASES = 0.1 + np.arange(4) / 40


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def _columns(path: Path, columns: list[str]) -> dict:
    return {key: np.asarray(value) for key, value in pq.read_table(path, columns=columns).to_pydict().items()}


class EpisodeReader:
    """Share causal observation, target projection and paired-window sampling."""

    pad_start = False

    def __init__(self, layout: HandLayout, task_prompt: str | None):
        self.layout = layout
        self.arm_slots = list(layout.arm_slots)
        self.hand_slots = list(layout.hand_slots)
        self.task_prompt = task_prompt
        self.video = Sys1VideoReader()
        self.episode = lru_cache(maxsize=2)(self._read_episode)

    def _actions(self, poses, measured_hand, reference):
        actions = np.zeros((50, 98), np.float32)
        actions[:, self.arm_slots] = base_relative_pose(poses, reference)
        actions[:, self.hand_slots] = measured_hand
        return actions

    def observation(self, episode: int, frame: int) -> dict:
        data = self.episode(episode)
        now = data["times"][frame]
        start = self.selection.get(str(episode), {}).get("start_time")
        selected = {}
        for name in ("arm", "hand"):
            times = data[name]["timestamp"]
            index = np.searchsorted(times, now, side="right") - 1
            if index < 0 or now - times[index] > 0.025 or (start is not None and times[index] < start):
                raise ValueError(f"No causal {name} observation for episode {episode}, frame {frame}")
            selected[name] = index
        ref = data["arm"]["tcp_pose"][selected["arm"]]
        state = np.zeros(98, np.float32)
        state[self.arm_slots] = np.r_[
            ref[:3], Rotation.from_quat(ref[3:], scalar_first=True).as_quat(canonical=True, scalar_first=True)
        ]
        state[self.hand_slots] = self.layout.to_radians(data["hand"]["actual_position"][selected["hand"]])
        return {"state": state, "pose": ref, "time": now}

    def prompt(self, episode: int) -> str:
        return self.task_prompt or self.episodes[episode]["tasks"][0]

    def group(self, episode: int, observation: dict, max_gap: float) -> dict:
        data = self.episode(episode)
        windows = [
            window_at(
                data["arm"], data["segments"], observation["time"] + offset, max_gap, pad_start=self.pad_start
            )
            for offset in PHASES
        ]
        references = np.stack([window[2] for window in windows])
        ages = (observation["time"] + PHASES) - observation["time"]
        meta = cache_metadata(ages, observation["pose"][None], references)
        return {
            "history": np.stack([window[0] for window in windows]),
            "target": np.stack([window[1] for window in windows]),
            "reference": references.astype(np.float32),
            "age": ages,
            "meta": meta,
        }


class NativeEpisodes(EpisodeReader):
    def __init__(
        self,
        root: Path,
        cameras: list[str],
        source_records: dict,
        selection: dict,
        layout: HandLayout,
        fixed_hand_target_sdk: list[float] | None,
        task_prompt: str | None,
    ):
        super().__init__(layout, task_prompt)
        self.root, self.cameras, self.source_records = root, cameras, source_records
        self.selection = selection
        self.fixed_hand = None if fixed_hand_target_sdk is None else layout.to_radians(fixed_hand_target_sdk)
        self.info = load_json(root / "meta/info.json")
        if self.info["fps"] != 30 or len(cameras) != 3:
            raise ValueError("Expected 30 Hz observations and three ordered camera streams")
        self.episodes = {
            row["episode_index"]: row
            for p in sorted((root / "meta/episodes").rglob("*.parquet"))
            for row in pq.read_table(p).to_pylist()
        }

    def _read_episode(self, episode: int) -> dict:
        directory = self.root / "high_rate" / f"episode_{episode:06d}"
        arm_path = self.root / self.source_records[episode]["path"]
        expected = self.source_records[episode].get("sha256")
        if expected is not None and digest(arm_path) != expected:
            raise ValueError(f"Native arm asset changed for episode {episode}")
        arm = _columns(arm_path, ["timestamp", "tcp_pose", "f_ext_tcp_frame"])
        hand = _columns(directory / "hand.parquet", ["timestamp", "actual_position"])
        windows = pq.read_table(directory / "frame_windows.parquet").to_pylist()
        windows = sorted(
            (row for row in windows if row["resource_type"] == "arm"), key=lambda row: row["frame_index"]
        )
        meta = self.episodes[episode]
        if [row["frame_index"] for row in windows] != list(range(meta["length"])):
            raise ValueError(f"Frame windows are incomplete for episode {episode}")
        times = np.array([row["start_timestamp"] for row in windows], np.float64)
        if any(
            not np.isfinite(t).all() or not (np.diff(t) > 0).all()
            for t in (times, arm["timestamp"], hand["timestamp"])
        ):
            raise ValueError(f"Nonmonotonic timestamps for episode {episode}")
        path = self.root / self.info["data_path"].format(
            chunk_index=meta["data/chunk_index"], file_index=meta["data/file_index"]
        )
        rows = pq.read_table(
            path, columns=["episode_index", "frame_index", "observation.eef_pose", "observation.state"]
        )
        rows = sorted(
            (row for row in rows.to_pylist() if row["episode_index"] == episode),
            key=lambda row: row["frame_index"],
        )
        if [row["frame_index"] for row in rows] != list(range(len(times))):
            raise ValueError(f"Table frames differ from native frames for episode {episode}")
        return {
            "arm": arm,
            "hand": hand,
            "times": times,
            "rows": rows,
            "segments": self.source_records[episode]["segments"],
        }

    def actions(self, episode: int, frame: int, reference: np.ndarray) -> np.ndarray:
        rows = self.episode(episode)["rows"]
        future = [rows[min(frame + i, len(rows) - 1)] for i in range(1, 51)]
        hand = self.fixed_hand
        if hand is None:
            hand = self.layout.to_radians([row["observation.state"][7:] for row in future])
        return self._actions([row["observation.eef_pose"] for row in future], hand, reference)

    def images(self, episode: int, frame: int):
        meta = self.episodes[episode]
        for camera in self.cameras:
            key = "observation.images." + camera
            prefix = "videos/" + key + "/"
            path = self.root / self.info["video_path"].format(
                video_key=key,
                chunk_index=meta[prefix + "chunk_index"],
                file_index=meta[prefix + "file_index"],
            )
            yield self.video.image(path, meta[prefix + "from_timestamp"] + frame / 30, 30)


class PreparedEpisodes(EpisodeReader):
    """Use measured hand feedback and pre-aligned next-frame targets."""

    pad_start = True

    def __init__(self, root: Path, cameras: list[str], layout: HandLayout, task_prompt: str | None):
        super().__init__(layout, task_prompt)
        self.root = root
        manifest = load_json(root / "dataset.json")
        if manifest["source_fps"] != 30 or manifest["hand_unit"] != "rad":
            raise ValueError("Prepared episodes require 30 Hz frames and hand radians")
        if manifest["hand_slots"] != self.hand_slots:
            raise ValueError("Prepared episode hand slots differ from the configured hand")
        self.episodes = {row["episode_index"]: row for row in manifest["episodes"]}
        self.selection = {}
        self.cameras = tuple(cameras)

    def _read_episode(self, episode: int) -> dict:
        path = self.root / "numeric" / f"episode_{episode:06d}.npz"
        meta = self.episodes[episode]
        if (expected := meta.get("numeric_sha256")) and digest(path) != expected:
            raise ValueError(f"Prepared numeric asset changed for episode {episode}")
        with np.load(path, allow_pickle=False) as arrays:
            times, arm_times, hand_times = (arrays[key] for key in ("frame_times", "arm_times", "hand_times"))
            pose, wrench, actual = (arrays[key] for key in ("arm_pose", "wrench", "hand_actual"))
            target_pose, target_hand = arrays["target_pose"], arrays["target_hand"]
        if any(
            not len(grid) or not np.isfinite(grid).all() or not (np.diff(grid) > 0).all()
            for grid in (times, arm_times, hand_times)
        ):
            raise ValueError(f"Invalid prepared timestamps for episode {episode}")
        width = len(self.hand_slots)
        shapes = (pose.shape, wrench.shape, actual.shape, target_pose.shape, target_hand.shape)
        expected_shapes = (
            (len(arm_times), 7),
            (len(arm_times), 6),
            (len(hand_times), width),
            (len(times), 7),
            (len(times), width),
        )
        if len(times) != meta["length"] or shapes != expected_shapes:
            raise ValueError(f"Prepared episode {episode} arrays do not match the timestamp and hand layout")
        return {
            "times": times,
            "arm": {"timestamp": arm_times, "tcp_pose": pose, "f_ext_tcp_frame": wrench},
            "hand": {"timestamp": hand_times, "actual_position": actual},
            "segments": [{"lo": 0, "hi": len(arm_times)}],
            "target_pose": target_pose,
            "target_hand": target_hand,
        }

    def actions(self, episode: int, frame: int, reference: np.ndarray) -> np.ndarray:
        data = self.episode(episode)
        indices = np.minimum(frame + np.arange(50), len(data["times"]) - 1)
        hand = self.layout.to_radians(data["target_hand"][indices])
        return self._actions(data["target_pose"][indices], hand, reference)

    def images(self, episode: int, frame: int):
        videos = self.episodes[episode]["videos"]
        paths = [Path(video["path"]) for video in videos]
        roles = tuple(
            video.get("camera") or path.parts[1].removeprefix("observation.images.")
            for video, path in zip(videos, paths, strict=True)
        )
        if roles != self.cameras:
            raise ValueError(f"Prepared camera order differs for episode {episode}")
        for video, path in zip(videos, paths, strict=True):
            yield self.video.image(self.root / path, video["start"] + frame / 30, 30)


def window_at(arm: dict, segments: list[dict], now: float, max_gap: float, *, pad_start: bool = False):
    times, pose, wrench = arm["timestamp"], arm["tcp_pose"], arm["f_ext_tcp_frame"]
    past = now + np.arange(-49, 1) / 120
    future = now + np.arange(1, 51) / 120
    if pad_start:
        if not times[0] <= now <= times[-1]:
            raise ValueError("Decision outside the recorded episode")
        past = np.maximum(past, times[0])
    segment = next(
        (
            segment
            for segment in segments
            if times[segment["lo"]] <= past[0] + 1e-9
            and (
                times[segment["hi"] - 1] >= future[-1] - 1e-9
                or (segment["hi"] == len(times) and now <= times[-1] + 1e-9)
            )
        ),
        None,
    )
    if segment is None:
        raise ValueError("SageVLA D0 window crosses a gap or has incomplete history")
    left = max(segment["lo"], np.searchsorted(times, past[0]) - 1)
    right = min(segment["hi"], np.searchsorted(times, future[-1], side="right") + 1)
    native = slice(left, right)
    ts = times[native] - now
    if pad_start and (np.diff(ts) > max_gap).any():
        raise ValueError("Prepared window crosses an internal signal gap")
    future = np.minimum(future, times[segment["hi"] - 1]) - now
    hp = interpolate_stream(
        ts, pose[native], past - now, max_gap=max_gap, max_hold=max_gap, cutoff=0, pose=True
    )
    hw = interpolate_stream(ts, wrench[native], past - now, max_gap=max_gap, max_hold=max_gap, cutoff=0)
    fp = interpolate_stream(ts, pose[native], future, max_gap=max_gap, pose=True)
    fw = interpolate_stream(ts, wrench[native], future, max_gap=max_gap)
    ref = hp[-1].copy()
    return np.c_[base_relative_pose(hp, ref), hw], np.c_[base_relative_pose(fp, ref), fw], ref
