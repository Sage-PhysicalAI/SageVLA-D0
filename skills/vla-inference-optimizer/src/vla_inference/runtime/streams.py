"""Event-joined independent branches, for stage-c experiments outside capture."""

import torch


def run_independent(branches, *, device):
    """Run zero-argument branches on side streams and join the caller stream.

    Branches must own their temporaries/outputs and not mutate shared storage.
    Caller owns input lifetimes until its stream passes the join. No host sync.
    Stream creation is outside CUDA Graph capture; this helper is not a PDL API.
    """
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("independent stream scheduling requires CUDA")
    with torch.cuda.device(device):
        parent = torch.cuda.current_stream(device)
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("create and capture a persistent stream plan separately")
        outputs = []
        streams = []
        for branch in branches:
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(parent)
            with torch.cuda.stream(stream):
                outputs.append(branch())
            streams.append(stream)
        for stream in streams:
            parent.wait_stream(stream)
        def record(value):
            if isinstance(value, torch.Tensor):
                value.record_stream(parent)
            elif isinstance(value, dict):
                for item in value.values():
                    record(item)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    record(item)

        for value in outputs:
            record(value)
    return outputs
