"""Prepared dataset contracts shared by all three training stages."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from lerobot.datasets.utils import load_json
from lerobot.policies.sagevla_d0.hand_layout import HAND_LAYOUTS, validate_layout

from .episodes import (
    GROUP_FORMAT,
    GROUP_TIMING,
    SYS0_NORMALIZATION,
    SYS1_NORMALIZATION,
    TAIL_POLICY,
    NativeEpisodes,
    PreparedEpisodes,
    digest,
)
from .observation import ObservationProcessor, Quantiles


class PreparedDataset(Dataset):
    def __init__(self, config: dict, stage: str, qwen: str):
        self.config, self.stage, self.qwen = config, stage, qwen
        hand = config.get("hand", "revo2")
        if hand not in HAND_LAYOUTS:
            raise ValueError("Expected data.hand to be revo2 or wuji")
        self.layout = HAND_LAYOUTS[hand]
        self.active_slots = self.layout.active_slots
        self.data_format = config.get("format", "lerobot_v3")
        if self.data_format not in ("lerobot_v3", "prepared_npz"):
            raise ValueError("Expected data.format to be lerobot_v3 or prepared_npz")
        if self.data_format == "prepared_npz" and self.layout.sdk_limits_rad is not None:
            raise ValueError("Prepared radian episodes require the Wuji hand layout")
        if hand == "wuji" and config.get("fixed_hand_target_sdk") is not None:
            raise ValueError("Wuji supervision uses measured hand radians")
        sys1_index_path = Path(config["sys1_index"])
        stats_path = Path(config["sys1_statistics"])
        sys1_index = load_json(sys1_index_path)
        stats = load_json(stats_path)
        if stats["identity"] != sys1_index["identity"] or stats["normalization"] != SYS1_NORMALIZATION:
            raise ValueError("Sys1 index and statistics differ")
        for key in ("observation.state", "action"):
            if (np.asarray(stats["statistics"][key]["count"])[self.active_slots] <= 0).any():
                raise ValueError(f"Missing active statistics for {key}")
        self.state_stats = Quantiles(stats["statistics"]["observation.state"], 98)
        self.action_stats = Quantiles(stats["statistics"]["action"], 98)
        self.identity = {
            "sys1_index": digest(sys1_index_path),
            "sys1_statistics": digest(stats_path),
            "cameras": config["cameras"],
            "fixed_hand_target_sdk": config.get("fixed_hand_target_sdk"),
            "task_prompt": config.get("task_prompt"),
        }
        recorded_layout = sys1_index["identity"]
        validate_layout(
            recorded_layout, hand=hand, arm_slots=self.layout.arm_slots, hand_slots=self.layout.hand_slots
        )
        if hand == "wuji":
            self.identity.update(self.layout.identity())
        recorded_cameras = sys1_index["identity"].get("cameras")
        if recorded_cameras is not None and recorded_cameras != config["cameras"]:
            raise ValueError("Camera order differs from the Sys1 index")
        if config.get("fixed_hand_target_sdk") != sys1_index["identity"].get("fixed_hand_target_sdk"):
            raise ValueError("Hand target policy differs from the Sys1 statistics")
        self.root = Path(config["root"])
        self.max_gap = 0.025
        if self.data_format == "prepared_npz":
            manifest_hash = digest(self.root / "dataset.json")
            if manifest_hash != recorded_layout["dataset_sha256"]:
                raise ValueError("Prepared manifest differs from the Sys1 index")
            self.identity["dataset_sha256"] = manifest_hash
        else:
            native_index_path = Path(config["native_index"])
            self.native_index = load_json(native_index_path)
            self.identity["native_index"] = digest(native_index_path)
            if self.native_index["sample_hz"] != 120:
                raise ValueError("SageVLA D0 requires 120 Hz high-rate assets")
            self.max_gap = self.native_index["max_gap"]
        if stage == "sys1":
            self.anchors = sys1_index["anchors"]
        else:
            self._load_groups(config, sys1_index)
        if not self.anchors:
            raise ValueError("Prepared data has no training anchors")
        self.reader = None
        self.processor = None

    def _load_groups(self, config, sys1_index):
        path = Path(config["joint_index"])
        joint = load_json(path)
        joint_hash = digest(path)
        stats_path = Path(config["sys0_statistics"])
        stats = load_json(stats_path)
        if joint["config"] != GROUP_TIMING:
            raise ValueError("SageVLA D0 requires the four-phase paired sampling contract")
        if self.data_format == "prepared_npz":
            matches = (
                joint["statistics_sha256"] == self.identity["sys1_statistics"]
                and joint["identity"] == sys1_index["identity"]
                and stats["provenance"]["dataset"]["source"] == sys1_index["identity"]
            )
        else:
            if (joint["format"], joint["future_policy"]) != (GROUP_FORMAT, TAIL_POLICY):
                raise ValueError("Unknown SageVLA D0 grouped-index format")
            matches = (
                joint["sys1_statistics_sha256"] == self.identity["sys1_statistics"]
                and joint["sys1_index_sha256"] == self.identity["sys1_index"]
                and joint["source"]["index_sha256"] == self.identity["native_index"]
                and joint["sys1_identity"] == sys1_index["identity"]
            )
        if not matches:
            raise ValueError("Grouped index does not match its native source or Sys1 assets")
        dataset = stats["provenance"]["dataset"]
        if (
            dataset["index_sha256"] != joint_hash
            or dataset["force_dim"] != 6
            or stats["provenance"]["mapping"] != SYS0_NORMALIZATION
        ):
            raise ValueError("Sys0 quantiles were not fitted on this grouped index")
        if inherited := config.get("pretrained_sys0_statistics"):
            self.identity["task_sys0_statistics"] = digest(stats_path)
            stats_path = Path(inherited)
            stats = load_json(stats_path)
            if stats.get("format") != "sagevla-d0-sys0-pretrain-quantiles-v1":
                raise ValueError("Unknown pretrained Sys0 normalization format")
        self.sys0_stats = Quantiles(stats, 13)
        self.identity.update(joint_index=joint_hash, sys0_statistics=digest(stats_path))
        self.anchors = joint["groups"]
        if not set(map(tuple, self.anchors)) <= set(map(tuple, sys1_index["anchors"])):
            raise ValueError("A grouped anchor is outside Sys1 supervision")

    def __len__(self):
        return len(self.anchors)

    def _initialize_worker(self):
        if self.data_format == "prepared_npz":
            self.reader = PreparedEpisodes(
                self.root, self.config["cameras"], self.layout, self.config.get("task_prompt")
            )
        else:
            selection = self.native_index.get("selection", {}).get("episodes", {})
            self.reader = NativeEpisodes(
                self.root,
                self.config["cameras"],
                {item["episode"]: item for item in self.native_index["episodes"]},
                selection,
                self.layout,
                self.config.get("fixed_hand_target_sdk"),
                self.config.get("task_prompt"),
            )
        self.processor = ObservationProcessor(self.qwen)

    def __getitem__(self, index):
        if self.reader is None:
            self._initialize_worker()
        episode, frame = self.anchors[index]
        observation = self.reader.observation(episode, frame)
        state = np.zeros(98, dtype=np.float32)
        state[self.active_slots] = self.state_stats.encode(
            observation["state"][self.active_slots], self.active_slots
        )
        state = torch.from_numpy(state)
        out = self.processor(
            state, self.reader.prompt(episode), self.reader.images(episode, frame), self.active_slots
        )
        if self.stage != "sys0":
            action = self.reader.actions(episode, frame, observation["pose"])
            normalized = np.zeros_like(action)
            normalized[:, self.active_slots] = self.action_stats.encode(
                action[:, self.active_slots], self.active_slots
            )
            out["action"] = torch.from_numpy(normalized)
        if self.stage != "sys1":
            group = self.reader.group(episode, observation, self.max_gap)
            meta = group["meta"].copy()
            meta[:, 1:] = self.sys0_stats.encode(meta[:, 1:], slice(0, 7))
            out.update(
                history=torch.from_numpy(self.sys0_stats.encode(group["history"])),
                target=torch.from_numpy(self.sys0_stats.encode(group["target"])),
                meta=torch.from_numpy(meta),
                observation_pose=torch.as_tensor(observation["pose"], dtype=torch.float32),
                reference_pose=torch.from_numpy(group["reference"]),
                age=torch.from_numpy(group["age"]),
            )
        return out

    @property
    def pose_quantiles(self):
        return (
            self.action_stats.low[list(self.layout.arm_slots)],
            self.action_stats.span[list(self.layout.arm_slots)],
            self.sys0_stats.low[:7],
            self.sys0_stats.span[:7],
        )


def collate_samples(samples):
    return {
        key: (torch.cat if key in ("pixels", "grids") else torch.stack)([sample[key] for sample in samples])
        for key in samples[0]
    }
