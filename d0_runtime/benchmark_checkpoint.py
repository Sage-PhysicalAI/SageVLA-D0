"""Read an InternVLA-D0 policy directory or a trusted training checkpoint."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def load_checkpoint(path, schema=None):
    path = Path(path)
    if path.is_dir() and not (path / "config.json").exists() and (path / "checkpoint.pt").is_file():
        path = path / "checkpoint.pt"
    if path.is_dir():
        payload = json.loads((path / "config.json").read_text())
        payload["statistics"] = json.loads((path / "stats.json").read_text())
        payload["model"] = load_file(str(path / "model.safetensors"), device="cpu")
    else:
        payload = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
    if schema is not None and payload["schema"] != schema:
        raise ValueError(f"Expected checkpoint schema {schema}, loaded {payload['schema']}")
    return payload
