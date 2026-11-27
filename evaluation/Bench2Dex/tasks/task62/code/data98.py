"""Read released Bench2Dex HDF5 without compacting its physical timeline."""
from __future__ import annotations

import io
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from adapter98 import ROBOT, Native98, canonical_mapping

CAMERAS = ("cam_stereo_left", "cam_stereo_right", "cam_wrist_left", "cam_wrist_right")
VIDEO_OFFSETS = np.array([0, 12, 25, 37, 50], dtype=np.int64)


def text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


class Episode:
    def __init__(self, path):
        self.path = Path(path)
        with h5py.File(self.path, "r") as f:
            if text(f["meta/robot_key"][()]) != ROBOT:
                raise ValueError("unqualified robot")
            if text(f["action/action_type"][()]) != "absolute" or text(f["action/control_mode"][()]) != "joint_position":
                raise ValueError("expected absolute joint_position commands")
            names = [text(x) for x in f["robot/joint_names"][:]]
            action_names = [text(x) for x in f["action/action_names"][:]]
            active = [name for name, (_, enabled) in canonical_mapping().items() if enabled]
            self.state_adapter = Native98(names, active)
            self.action_adapter = Native98(action_names, active)
            self.qpos = f["robot/qpos"][:]
            self.commanded = f["action/commanded"][:]
            total = len(self.qpos)
            if self.qpos.shape != (total, 46) or self.commanded.shape != (total, 46):
                raise ValueError("unexpected native dimensions")
            self.sim_steps = f["time/sim_step"][:]
            if np.any(np.diff(self.sim_steps) <= 0):
                raise ValueError("nonmonotonic simulation timeline")
            self.fps = float(f["meta/effective_fps"][()])
            if self.fps != 20.0:
                raise ValueError("unqualified sampling frequency")
            self.length = total
            if "meta/homing_start_sim_step" not in f:
                raise ValueError("explicit homing marker is required by the release protocol")
            cutoff = int(f["meta/homing_start_sim_step"][()])
            if cutoff < 0:
                raise ValueError("invalid homing marker")
            self.length = int(np.searchsorted(self.sim_steps, cutoff))
            self.frame_valid = np.asarray(f["frame_valid"][:], dtype=bool)
            self.action_valid = np.asarray(f["action/action_valid"][:], dtype=bool)
            self.action_valid &= np.isfinite(self.commanded).all(axis=1)
            self.frame_valid &= np.isfinite(self.qpos).all(axis=1)
            for camera in CAMERAS:
                if len(f[f"cameras/{camera}/rgb"]) != total:
                    raise ValueError("camera timeline mismatch")
            self.instruction = text(f["meta/instruction"][()])
            if not self.instruction.strip():
                raise ValueError("missing task instruction")
            self.scene = text(f["meta/scene_name"][()])
            self.source_scene = self.scene
            if self.scene == "62_pet_shoebox_accessory_pack":
                self.scene = "62_shoebox_accessory_pack"
            self.success = bool(f["meta/success"][()])
        # Match official same-frame state/command pairing; never shift +1 or
        # compress invalid frames. Keep a per-horizon mask for internal gaps.
        self.starts = np.flatnonzero((self.frame_valid & self.action_valid)[:self.length])
        self.states = np.zeros((total, 98), dtype=np.float32)
        self.actions = np.zeros((total, 98), dtype=np.float32)
        self.states[:, self.state_adapter.slots] = np.where(self.frame_valid[:, None], self.qpos * np.asarray(self.state_adapter.signs)[None,:], 0)
        for native, (slot, enabled) in enumerate(zip(self.action_adapter.slots, self.action_adapter.active)):
            if enabled:
                self.actions[:, slot] = np.where(self.action_valid, self.commanded[:, native] * self.action_adapter.signs[native], 0)
        self.state_mask = np.asarray(self.state_adapter.state_mask, dtype=bool)
        self.action_mask = np.asarray(self.action_adapter.action_mask, dtype=bool)

    def summary(self):
        return dict(path=str(self.path), scene=self.scene, source_scene=self.source_scene, source_frames=len(self.qpos),
                    before_homing=self.length, eligible_starts=len(self.starts), fps=self.fps,
                    state_active=int(self.state_mask.sum()), action_active=int(self.action_mask.sum()),
                    native_joint_names=list(self.state_adapter.names), success=self.success,
                    state_action_pairing="same_frame_as_upstream_loader", cameras=list(CAMERAS))

    def read(self, index, *, images=True):
        start = int(self.starts[index])
        requested = np.arange(50) + start
        indices = np.minimum(requested, self.length - 1)
        action_pad = requested >= self.length
        valid = ~action_pad & self.frame_valid[indices] & self.action_valid[indices]
        action_mask = valid[:, None] & self.action_mask[None, :]
        video_requested = start + VIDEO_OFFSETS
        video_indices = np.minimum(video_requested, self.length - 1)
        video_pad = (video_requested >= self.length) | ~self.frame_valid[video_indices]
        data = {
            "observation.state": self.states[start].copy(),
            "action": np.where(action_mask, self.actions[indices], 0),
            "state_mask": self.state_mask.copy(), "action_mask": action_mask,
            "action_is_pad": action_pad | ~valid, "video_frames_is_pad": video_pad,
            "task": self.instruction, "robot_type": ROBOT,
            "frame_index": start, "scene": self.scene,
        }
        if images:
            with h5py.File(self.path, "r") as f:
                def decode(camera, frame):
                    raw = f[f"cameras/{camera}/rgb"][frame]
                    image = Image.open(io.BytesIO(bytes(raw))).convert("RGB")
                    return np.asarray(image).copy()
                data["images"] = [decode(c, start) for c in CAMERAS]
                data["video"] = [decode(CAMERAS[0], int(i)) for i in video_indices]
        return data


def statistics(episodes):
    result = {}
    for key, attr, validity, mask_attr in (
        ("observation.state", "states", "frame_valid", "state_mask"),
        ("action", "actions", "action_valid", "action_mask"),
    ):
        count = np.zeros(98, np.int64)
        mean = np.zeros(98, np.float64)
        m2 = np.zeros(98, np.float64)
        for episode in episodes:
            valid = getattr(episode, validity)[:episode.length] & episode.frame_valid[:episode.length]
            values = getattr(episode, attr)[:episode.length][valid].astype(np.float64)
            mask = getattr(episode, mask_attr)
            n = len(values)
            if not n:
                continue
            bmean = values.mean(0)
            bm2 = ((values - bmean) ** 2).sum(0)
            total = count[mask] + n
            delta = bmean[mask] - mean[mask]
            m2[mask] += bm2[mask] + delta ** 2 * count[mask] * n / total
            mean[mask] += delta * n / total
            count[mask] = total
        std = np.sqrt(np.divide(m2, count, out=np.zeros_like(m2), where=count > 0))
        result[key] = dict(count=count.tolist(), mean=mean.tolist(), std=std.tolist())
    return {ROBOT: result}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("episode", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    episode = Episode(args.episode)
    sample = episode.read(0)
    tail = episode.read(len(episode.starts) - 1, images=False)
    report = episode.summary()
    report.update(first_action_shape=list(sample["action"].shape),
                  image_shapes=[list(x.shape) for x in sample["images"]],
                  tail_action_valid=int(tail["action_mask"].any(1).sum()),
                  tail_video_padding=tail["video_frames_is_pad"].tolist())
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "native_joint_names"}, indent=2))
