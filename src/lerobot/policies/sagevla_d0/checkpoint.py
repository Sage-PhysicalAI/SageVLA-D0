"""Post-training checkpoint state, atomic saves and exact resume."""

import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.distributed as dist

FORMAT = "sagevla-d0-posttrain-v1"


class JointEMA:
    """Keep FP32 averages of trainable joint parameters only, never frozen Sys1."""

    def __init__(self, model: torch.nn.Module, decay: float):
        if not 0 <= decay < 1:
            raise ValueError("Invalid EMA decay")
        self.decay, self.updates = decay, 0
        self.parameters = {
            n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        current = {n: p for n, p in model.named_parameters() if p.requires_grad}
        if current.keys() != self.parameters.keys():
            raise ValueError("Trainable parameter set changed during EMA")
        for name, value in self.parameters.items():
            value.lerp_(current[name].detach().float(), 1 - self.decay)
        self.updates += 1

    def state_dict(self) -> dict:
        return {"decay": self.decay, "updates": self.updates, "parameters": self.parameters}

    def load_state_dict(self, state: dict) -> None:
        if state["decay"] != self.decay or state["parameters"].keys() != self.parameters.keys():
            raise ValueError("EMA identity mismatch")
        if state["updates"] < 0:
            raise ValueError("Invalid EMA update count")
        for name, value in self.parameters.items():
            source = state["parameters"][name]
            if value.shape != source.shape:
                raise ValueError(f"EMA shape mismatch: {name}")
        for name, value in self.parameters.items():
            value.copy_(state["parameters"][name])
        self.updates = state["updates"]


def read_payload(path: str | Path) -> dict:
    """Open a tensor checkpoint without restoring Python objects or eager tensor copies."""
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def branch_state(state: dict, branch: str) -> dict:
    prefix = f"{branch}."
    return {name.removeprefix(prefix): value for name, value in state.items() if name.startswith(prefix)}


def capture_rng(device):
    name, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "numpy": (name, keys.tolist(), position, has_gauss, cached),
        "python": random.getstate(),
    }


def restore_rng(state, device):
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    name, keys, *tail = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), *tail))
    random.setstate(state["python"])


def save(path: Path, model, ema, optimizer, scheduler, *, step, identity, device, save_resume_state):
    """Publish only after all participating ranks and the filesystem write succeed."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    rng = None
    if save_resume_state:
        local = capture_rng(device)
        if dist.is_initialized():
            rng = [None] * dist.get_world_size() if rank == 0 else None
            dist.gather_object(local, rng, dst=0)
        else:
            rng = [local]
    if rank == 0:
        payload = {
            "format": FORMAT,
            "step": step,
            "identity": identity,
            "model": model.state_dict(),
            "ema": ema.state_dict() if ema is not None else None,
        }
        if save_resume_state:
            payload["resume"] = {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng": rng,
            }
        with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as scratch:
            pending = Path(scratch) / path.name
            with pending.open("wb") as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            pending.replace(path)
    if dist.is_initialized():
        dist.barrier()


def load(path: Path, model, ema, optimizer, scheduler, *, identity, device, rank):
    payload = read_payload(path)
    if payload.get("format") != FORMAT or "resume" not in payload:
        raise ValueError("Resume requires a SageVLA D0 checkpoint saved with save_resume_state enabled")
    if payload["identity"] != identity:
        raise ValueError("Resume stage, data, initialization or training recipe differs")
    model.load_state_dict(payload["model"], strict=True)
    if ema is not None:
        ema.load_state_dict(payload["ema"])
        if ema.updates != payload["step"]:
            raise ValueError("EMA update count differs from checkpoint step")
    saved = payload["resume"]
    optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    restore_rng(saved["rng"][rank], device)
    return payload["step"]
