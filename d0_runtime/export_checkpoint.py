"""Export policy tensors and normalization from a trusted InternVLA-D0 .pt file."""
import argparse
import json
from pathlib import Path
import tempfile

import torch
from safetensors.torch import save_file


def export_checkpoint(source, destination):
    payload = torch.load(source, map_location="cpu", mmap=True, weights_only=False)
    # These fields describe the policy and its training provenance without
    # publishing optimizer state, dataset paths or machine-specific configuration.
    recipe = payload["recipe"]
    fields = ("schema", "state_dim", "action_dim", "horizon", "tokenize_state",
              "action_semantics", "tasks", "initialization_step", "resume_step",
              "steps", "action_video_fast_weights", "schedule_extension")
    config = {
        "model_type": "internvla_d0",
        "step": payload["step"],
        "recipe": {key: recipe[key] for key in fields if key in recipe},
    }
    if "schema" in payload:
        config["schema"] = payload["schema"]
    if "versions" in payload:
        config["versions"] = payload["versions"]
    config["recipe"].setdefault("state_dim", 98)
    config["recipe"].setdefault("action_dim", 98)
    config["recipe"].setdefault("horizon", 50)

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Keep every state_dict key, including tied weights. Safetensors requires
    # separate storage when two serialized tensors refer to the same memory.
    state = {}
    storage = set()
    for key, tensor in payload["model"].items():
        tensor = tensor.detach().contiguous()
        address = tensor.untyped_storage().data_ptr()
        state[key] = tensor.clone() if address in storage else tensor
        storage.add(address)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        package = Path(temporary) / "policy"
        package.mkdir()
        save_file(state, str(package / "model.safetensors"), metadata={"format": "pt"})
        for name, data in (("config", config), ("stats", payload.get("statistics"))):
            (package / f"{name}.json").write_text(
                json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
            )
        package.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.directory)
