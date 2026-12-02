"""Cached TorchCodec CPU decoding with the Sys1 causal video-time contract."""

import math
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

TIMESTAMP_EPSILON = 1e-5
MAX_DECODERS = 32


def pad_rgb(rgb: np.ndarray) -> np.ndarray:
    image = ImageOps.pad(Image.fromarray(rgb), (224, 224), method=Image.Resampling.BILINEAR, color=0)
    return np.array(image)


def prepare_rgb(rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(pad_rgb(rgb)).permute(2, 0, 1).float() / 255


def require_torchcodec():
    """Fail explicitly instead of silently changing the requested video backend."""
    try:
        from torchcodec.decoders import VideoDecoder
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(
            "Sys1 requires TorchCodec and its FFmpeg shared libraries. "
            "Expose FFmpeg shared libraries to the training interpreter. "
            "PyAV fallback is disabled."
        ) from exc
    return VideoDecoder


class Sys1VideoReader:
    """Bound native decoder handles per dataset/process; never serialize handles.

    Like OpenPI's LeRobot backend, reuse TorchCodec decoders on CPU. Sys1 keeps
    its existing timestamp selection rather than rounding to a nearest frame.
    DataLoader workers own separate instances; concurrent threads are not used.
    """

    def __init__(self, max_decoders: int = MAX_DECODERS) -> None:
        if max_decoders < 1:
            raise ValueError("Expected a positive decoder cache capacity")
        self.max_decoders = max_decoders
        self._pid = os.getpid()
        self._decoders = OrderedDict()

    def __getstate__(self) -> dict:
        return {"max_decoders": self.max_decoders}

    def __setstate__(self, state: dict) -> None:
        self.__init__(**state)

    def clear(self) -> None:
        # TorchCodec owns and releases its file handles with the decoder.
        self._decoders.clear()

    def _decoder(self, path: str | Path):
        if self._pid != os.getpid():
            self.clear()
            self._pid = os.getpid()
        path = str(path)
        if path not in self._decoders:
            if len(self._decoders) >= self.max_decoders:
                self._decoders.popitem(last=False)
            self._decoders[path] = require_torchcodec()(
                path, seek_mode="exact", device="cpu", num_ffmpeg_threads=1
            )
        self._decoders.move_to_end(path)
        return self._decoders[path]

    def image(self, path: str | Path, timestamp: float, fps: float) -> torch.Tensor:
        if not math.isfinite(timestamp) or timestamp < 0 or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video query timestamp/rate")
        frame = self._decoder(path).get_frame_played_at(timestamp + TIMESTAMP_EPSILON)
        age = timestamp - frame.pts_seconds
        if not math.isfinite(age) or not -TIMESTAMP_EPSILON <= age <= 1 / fps + TIMESTAMP_EPSILON:
            raise ValueError(
                f"Missing/stale or future video frame: query={timestamp}, pts={frame.pts_seconds}"
            )
        return prepare_rgb(frame.data.permute(1, 2, 0).numpy())
