"""Load a benchmark checkpoint for inference."""
import torch


def load_checkpoint(path, schema, expected_step=None):
    payload = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
    if payload["schema"] != schema:
        raise ValueError(f"Expected checkpoint schema {schema}, loaded {payload['schema']}")
    if expected_step is not None and payload.get("step") != expected_step:
        raise ValueError(f"Expected step {expected_step}, loaded {payload.get('step')}")
    return payload
