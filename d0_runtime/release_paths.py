"""Local paths for published checkpoints and the two backbone downloads."""
import os
from pathlib import Path


def asset_path(variable, default, pt_path):
    configured = os.environ.get(variable)
    if configured:
        return Path(configured).expanduser().resolve()
    local = Path(default).expanduser()
    if local.exists() or not pt_path.exists():
        return local.resolve()
    return pt_path


_pt_models = Path("/path/to/private-resource")
_models = Path.home() / "models/InternVLA-D0"
CHECKPOINT_ROOT = asset_path("D0_CKPT_ROOT", "release_D0",
                             Path("/path/to/private-resource"))
QWEN = asset_path("INTERNVLA_QWEN_PATH", _models / "Qwen3.5-2B", _pt_models / "models--Qwen--Qwen3.5-2B")
WAN = asset_path("D0_WAN_PATH", _models / "Wan2.2-TI2V-5B", _pt_models / "Wan2.2-TI2V-5B")


def dexjoco_checkpoint():
    return CHECKPOINT_ROOT / "dexjoco/checkpoint.pt"
