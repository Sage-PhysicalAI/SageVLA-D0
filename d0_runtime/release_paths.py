"""Local paths for published checkpoints and the two backbone downloads."""
import os
from pathlib import Path


def asset_path(variable, default):
    return Path(os.environ.get(variable) or default).expanduser().resolve()


_models = Path.home() / "models/InternVLA-D0"
CHECKPOINT_ROOT = asset_path("D0_CKPT_ROOT", "release_D0")
QWEN = asset_path("INTERNVLA_QWEN_PATH", _models / "Qwen3.5-2B")
WAN = asset_path("D0_WAN_PATH", _models / "Wan2.2-TI2V-5B")
A15_BASE = asset_path("D0_A15_BASE", Path.home() / "models/InternVLA-A1.5-base")


def dexjoco_checkpoint():
    return CHECKPOINT_ROOT / "dexjoco"
