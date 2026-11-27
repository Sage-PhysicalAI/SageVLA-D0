"""Read-only, episode-scoped numeric windows; no HF fingerprint/cache writes."""

import json
from pathlib import Path

import numpy as np
import torch

from .dexjoco98 import training98

HORIZON = 50


class TaskNormalization:
    """Masked mean/std normalization shared by both initialization routes."""

    def __init__(self, stats: dict):
        self.parameters = {}
        for key in ("observation.state", "action"):
            item = stats[key]
            mean = torch.tensor(item["mean"], dtype=torch.float32)
            std = torch.tensor(item["std"], dtype=torch.float32)
            count = torch.tensor(item["count"], dtype=torch.int64)
            if mean.shape != (98,) or std.shape != (98,) or count.shape != (98,):
                raise ValueError("normalization_width98")
            if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
                raise ValueError("nonfinite_normalization")
            if (std < 0).any() or (count < 0).any():
                raise ValueError("negative_normalization")
            self.parameters[key] = (mean, std.clamp_min(1e-6), count > 0)

    def transform(self, key: str, value: torch.Tensor, mask: torch.Tensor, *, inverse=False):
        mean, scale, available = (item.to(value.device) for item in self.parameters[key])
        if value.shape != mask.shape or value.shape[-1] != 98 or mask.dtype != torch.bool:
            raise ValueError("normalization_mask_shape")
        if (mask & ~available).any() or not torch.isfinite(value).all():
            raise ValueError("normalization_missing_or_nonfinite")
        result = value * scale + mean if inverse else (value - mean) / scale
        return torch.where(mask, result, torch.zeros_like(result))


class NumericWindows98:
    """Only full H50 windows; one numeric parquet cached per reader process.

    Camera references are returned separately for a real video decoder. This
    reader never substitutes dummy pixels or lets a window cross an episode.
    """

    def __init__(self, root: Path):
        import pyarrow.dataset as pads

        self.root = Path(root).resolve(strict=True)
        self.info = json.loads((self.root / "meta/info.json").read_text())
        self.episodes = pads.dataset(self.root / "meta/episodes", format="parquet").to_table().to_pylist()
        self.episodes.sort(key=lambda row: int(row["episode_index"]))
        if len(self.episodes) != self.info["total_episodes"]:
            raise ValueError("episode_inventory_mismatch")
        ids = [int(row["episode_index"]) for row in self.episodes]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate_episode")
        self.ends = np.cumsum([max(int(row["length"]) - HORIZON + 1, 0) for row in self.episodes])
        self.camera_keys = sorted(
            key for key in self.info["features"] if key.startswith("observation.images.")
        )
        self._cached_path = None
        self._cached_table = None

    def __len__(self):
        return int(self.ends[-1]) if len(self.ends) else 0

    def _path(self, template: str, **fields) -> Path:
        path = (self.root / template.format(**fields)).resolve(strict=True)
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError("dataset_path_escape")
        return path

    def __getitem__(self, index: int) -> dict:
        import pyarrow.parquet as pq

        if not 0 <= index < len(self):
            raise IndexError(index)
        position = int(np.searchsorted(self.ends, index, side="right"))
        episode = self.episodes[position]
        offset = index - (int(self.ends[position - 1]) if position else 0)
        path = self._path(
            self.info["data_path"],
            chunk_index=int(episode["data/chunk_index"]),
            file_index=int(episode["data/file_index"]),
        )
        if path != self._cached_path:
            self._cached_table = pq.read_table(
                path,
                columns=["index", "episode_index", "frame_index", "timestamp", "observation.state", "action"],
            )
            self._cached_path = path
        table = self._cached_table
        global_index = int(episode["dataset_from_index"]) + offset
        indices = np.asarray(table["index"].to_numpy())
        matches = np.flatnonzero(indices == global_index)
        if len(matches) != 1:
            raise ValueError("numeric_start_index_not_unique")
        rows = table.slice(int(matches[0]), HORIZON).to_pylist()
        if len(rows) != HORIZON or any(
            int(row["episode_index"]) != int(episode["episode_index"])
            or int(row["index"]) != global_index + i
            or int(row["frame_index"]) != offset + i
            for i, row in enumerate(rows)
        ):
            raise ValueError("noncontiguous_episode_window")
        state = torch.tensor(rows[0]["observation.state"], dtype=torch.float32)
        actions = torch.tensor([row["action"] for row in rows], dtype=torch.float32)
        robot_type = {(23, 22): "dexjoco_single_arm", (46, 44): "dexjoco_dual_arm"}.get(
            (state.shape[-1], actions.shape[-1])
        )
        if robot_type is None:
            raise ValueError("unsupported_raw_dimensions")
        camera_frames = {}
        for key in self.camera_keys:
            prefix = "videos/" + key + "/"
            camera_frames[key] = {
                "path": self._path(
                    self.info["video_path"],
                    video_key=key,
                    chunk_index=int(episode[prefix + "chunk_index"]),
                    file_index=int(episode[prefix + "file_index"]),
                ),
                "timestamp": float(episode[prefix + "from_timestamp"]) + offset / float(self.info["fps"]),
            }
        return {
            **training98(state, actions, robot_type),
            "raw_state": state,
            "robot_type": robot_type,
            "task": episode["tasks"][0],
            "episode_index": int(episode["episode_index"]),
            "frame_index": offset,
            "camera_frames": camera_frames,
        }
