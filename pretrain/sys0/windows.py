"""Four release Sys0 decisions per causal three-source Sys1 observation."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from lerobot.datasets.sagevla_d0.episodes import PHASES
from lerobot.datasets.sagevla_d0.interpolation import interpolate_stream
from lerobot.policies.sagevla_d0.pose import base_relative_pose, cache_metadata
from observations import ROLES, VideoFrames, normalize_state, semantic_condition


def read(path):
    return json.loads(Path(path).read_text())


def columns(path, names=None):
    table = pq.read_table(path, columns=names)
    data = {}
    for name in table.column_names:
        col = table[name].combine_chunks()
        if pa.types.is_fixed_size_list(col.type):
            data[name] = col.values.to_numpy().reshape(len(col), col.type.list_size)
        elif pa.types.is_list(col.type):
            data[name] = np.asarray(col.to_pylist())
        else:
            data[name] = col.to_numpy(zero_copy_only=False)
    return data


def pose7(p):
    a, b = p[3:6], p[6:9]
    return np.r_[
        p[:3],
        Rotation.from_matrix(np.stack([a, b, np.cross(a, b)], axis=1)).as_quat(
            canonical=True, scalar_first=True
        ),
    ]


def grouped(pose, force, gap, hold):
    # Both streams use seconds relative to the actual Sys1 observation anchor.
    past = PHASES[:, None] + np.arange(-49, 1) / 120
    future = PHASES[:, None] + np.arange(1, 51) / 120
    hs, fs = [], []
    for (times, values), is_pose in [(pose, True), (force, False)]:
        lo = max(0, np.searchsorted(times, past.min()) - 1)
        hi = np.searchsorted(times, future.max(), side="right") + 1
        t, v = times[lo:hi], values[lo:hi]
        h = np.stack(
            [
                interpolate_stream(t, v, q, max_gap=gap, cutoff=phase, max_hold=hold, pose=is_pose)
                for phase, q in zip(PHASES, past, strict=True)
            ]
        )
        f = interpolate_stream(t, v, future.ravel(), max_gap=gap, pose=is_pose).reshape(4, 50, -1)
        hs.append(h)
        fs.append(f)
    ref = hs[0][:, -1]

    def relative(p):
        return base_relative_pose(p.reshape(-1, 7), np.repeat(ref, 50, axis=0)).reshape(4, 50, 7)

    return (np.concatenate((relative(hs[0]), hs[1]), -1), np.concatenate((relative(fs[0]), fs[1]), -1), ref)


class SourceWindows:
    def __init__(self, config):
        prepared = Path(config["prepared"])
        manifest = read(prepared / "prepared.json")
        obs = Path(config.get("observations", manifest["observation_root"]))
        self.info = read(obs / "prepared.json")
        self.rh_stats = read(prepared / "rh_action_statistics.json")
        self.sources = {}
        self.names = manifest["sources"]
        offset = 0
        for name, row in zip(self.names, read(obs / "datasets.json")["sources"], strict=True):
            valid = np.load(prepared / (name + ".npy"), mmap_mode="r")
            if name == "RH20T":
                index = read(row["index"])
                ranges = index["ranges"]
                ends = np.cumsum([r["count"] for r in ranges])
                spec = dict(root=Path(index["root"]), ranges=ranges, ends=ends)
                n = ends[-1]
            else:
                root = Path(row["root"])
                src = read(root / "manifest.json")
                if src["dataset_id"] != name:
                    raise ValueError("Source index order differs")
                selected = np.load(row["index"], mmap_mode="r")
                spec = dict(
                    root=root,
                    selected=selected,
                    samples=columns(root / "samples.parquet"),
                    tasks={
                        r["task_index"]: r["task"] for r in pq.read_table(root / "tasks.parquet").to_pylist()
                    },
                    cfg=src["window_config"],
                    hz=src["native_nominal_hz"],
                )
                n = len(selected)
            if len(valid) == 0 or valid.min() < offset or valid.max() >= offset + n:
                raise ValueError(f"Invalid global indices for {name}")
            self.sources[name] = dict(**spec, valid=valid, offset=offset)
            offset += n
        self.video = VideoFrames()
        self.episode = lru_cache(maxsize=4)(self._episode)

    def _episode(self, name, eid):
        spec = self.sources[name]
        if name == "RH20T":
            root = spec["root"] / "scenes" / eid
            meta = read(root / "manifest.json")
            native = columns(
                Path(meta["source_scene"]) / "native.parquet",
                ["timestamp_ms", "segment_id", "tcp_native", "wrench_native_base_zeroed"],
            )
            grid = columns(
                root / "arm_100hz.parquet",
                ["timestamp_ms", "source_segment_id"]
                + [role + "_" + key for role in ROLES[name] for key in ("timestamp_ms", "raw_frame")],
            )
            return native, grid, read(root / "cameras.json")
        root = spec["root"] / "episodes" / f"episode_{eid:06d}"
        meta = read(root / "manifest.json")
        camera = {key: columns(root / val["table"]) for key, val in meta["cameras"].items()}
        cache = Path(self.info["native"][name]["state_cache"]) / f"episode_{eid:06d}.npz"
        with np.load(cache) as state:
            numeric = {k: state[k] for k in ("values", "source_time")}
        return columns(root / "pose.parquet"), columns(root / "force.parquet"), meta, camera, numeric

    def sample(self, name, index, *, images=True):
        spec = self.sources[name]
        local = int(spec["valid"][index] - spec["offset"])
        refs, cfg = [], None
        state, mask = np.zeros(98, np.float32), np.zeros(98, bool)
        if name == "RH20T":
            i = int(np.searchsorted(spec["ends"], local, side="right"))
            row = spec["ranges"][i]
            a = row["anchor_row_start"] + local - (spec["ends"][i - 1] if i else 0)
            native, grid, cameras = self.episode(name, row["scene"])
            stamp = grid["timestamp_ms"][a]
            keep = native["segment_id"] == grid["source_segment_id"][a]
            t = (native["timestamp_ms"][keep] - stamp) / 1000
            pose = t, native["tcp_native"][keep]
            force = t, native["wrench_native_base_zeroed"][keep]
            gap = hold = 0.030000001
            obs = interpolate_stream(
                *pose, np.array([0.0]), max_gap=gap, cutoff=0.0, max_hold=hold, pose=True
            )[0]
            rot = Rotation.from_quat(obs[3:], scalar_first=True).as_matrix()
            state[25:34] = np.r_[obs[:3], rot[:, 0], rot[:, 1]]
            mask[25:34] = True
            cfg = row["cfg"]
            stats = self.info["rh_statistics"][str(cfg)]
            times = [grid[r + "_timestamp_ms"][a] for r in ROLES[name]]
            if min(times) < stamp - 150 or max(times) > stamp or max(times) - min(times) > 100:
                raise ValueError("Noncausal or stale RH20T image")
            for r in ROLES[name]:
                refs.append((cameras["cameras"][cameras["roles"][r]]["video"], grid[r + "_raw_frame"][a]))
            label = Path(row["raw_scene"]).name.split("_user_")[0]
            action_stats, hz = self.rh_stats, 30.0
        else:
            pos = spec["selected"][local]
            s = {k: v[pos] for k, v in spec["samples"].items()}
            p, f, meta, cameras, numeric = self.episode(name, int(s["episode_id"]))
            now, seg = s["anchor_time"], s["segment_id"]

            def stream(x):
                k = x["segment_id"] == seg
                return x["timestamp"][k] - now, x["value"][k]

            pose, force = stream(p), stream(f)
            gap, hold = spec["cfg"]["max_gap_s"], spec["cfg"]["max_history_hold_s"]
            times = []
            for r in ROLES[name]:
                key = "observation.images." + r
                cam = cameras[key]
                ix = np.searchsorted(cam["timestamp"], now, side="right") - 1
                if (
                    ix < 0
                    or cam["segment_id"][ix] != seg
                    or now - cam["timestamp"][ix] > spec["cfg"]["max_image_age_s"] + 1e-9
                ):
                    raise ValueError("Missing causal image")
                times.append(cam["timestamp"][ix])
                m = meta["cameras"][key]
                refs.append((m["video_path"], round(cam["video_timestamp"][ix] * m["fps"])))
            if max(times) - min(times) > spec["cfg"]["max_camera_skew_s"] + 1e-9:
                raise ValueError("Camera skew")
            frame = s["anchor_frame_index"]
            if abs(numeric["source_time"][frame] - now) > 1e-8:
                raise ValueError("Native state and anchor differ")
            slots = self.info["native"][name]["cached_active_slots"]
            state[slots], mask[slots] = numeric["values"][frame], True
            obs = pose7(state[25:34])
            stats = self.info["native"][name]["statistics"]
            label = spec["tasks"][s["task_index"]]
            action_stats, hz = stats["action"], spec["hz"]
        hist, target, ref = grouped(pose, force, gap, hold)
        if not images:
            return target
        mean, std = (np.asarray(action_stats[k])[25:34] for k in ("mean", "std"))
        if name != "FMB":
            std = np.maximum(std, [0.01] * 3 + [0.05] * 6)
        condition = semantic_condition(name, ROLES[name], cfg)
        fields = [
            v
            for v in condition.rstrip(".").split("; ")
            if not v.startswith(("Output:", "Requested blocks:", "Block target streams:"))
        ]
        return dict(
            history=hist,
            target=target,
            reference_pose=ref,
            age=PHASES,
            observation_pose=obs,
            meta=cache_metadata(PHASES, obs[None], ref),
            state=normalize_state(state, mask, stats, scale_floor=name != "FMB"),
            images=[self.video.read(str(p), int(i)) for p, i in refs],
            task=label,
            condition="Output: eef; Requested blocks: eef_right; " + "; ".join(fields) + ".",
            mean=mean,
            std=std + 1e-6,
            hz=hz,
        )
