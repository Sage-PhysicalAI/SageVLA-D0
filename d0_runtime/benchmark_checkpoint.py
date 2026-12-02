"""Load a benchmark checkpoint for inference."""
import torch


def load_checkpoint(path, schema):
    payload = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
    if payload["schema"] != schema:
        raise ValueError(f"Expected checkpoint schema {schema}, loaded {payload['schema']}")
    return payload
