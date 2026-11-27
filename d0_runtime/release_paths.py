"""Location of the mounted InternVLA-D0 release and its backbone assets."""
import os
from pathlib import Path

CHECKPOINT_ROOT = Path(os.getenv("D0_CKPT_ROOT", "/path/to/private-resource"))
MODEL_ROOT = Path("/path/to/private-resource")
WAN = Path(os.getenv("D0_WAN_PATH", MODEL_ROOT / "Wan2.2-TI2V-5B"))
QWEN = Path(os.getenv("INTERNVLA_QWEN_PATH", MODEL_ROOT / "models--Qwen--Qwen3.5-2B"))


def dexjoco_checkpoint(step):
    if type(step) is not int or step != 200000:
        raise ValueError("DexJoCo release requires C350/post200000")
    return str(CHECKPOINT_ROOT / "bench/dexjoco/checkpoint.pt")
