"""Host-side contracts. No implicit casts, layout copies or device fallback."""

import math

import torch


def tensor(x, *, ndim=None, dtypes=(torch.float16, torch.bfloat16, torch.float32)):
    if not isinstance(x, torch.Tensor) or x.device.type != "cuda":
        raise ValueError("expected a CUDA tensor")
    if not x.is_contiguous() or x.dtype not in dtypes:
        raise ValueError("expected contiguous tensor with a supported dtype")
    if ndim is not None and x.ndim != ndim:
        raise ValueError(f"expected rank {ndim}")
    if x.numel() == 0:
        raise ValueError("empty tensors are unsupported")
    if x.requires_grad:
        raise ValueError("inference operators do not support autograd; detach inputs")
    return x


def compatible(x, *others):
    for value in others:
        if value is not None:
            tensor(value)
            if value.device != x.device or value.dtype != x.dtype:
                raise ValueError("operands must have the same device and dtype")


def output(x, shape, out=None, *, inputs=(), dtype=None):
    dtype = dtype or x.dtype
    if out is None:
        return torch.empty(shape, device=x.device, dtype=dtype)
    tensor(out)
    if tuple(out.shape) != tuple(shape) or out.device != x.device or out.dtype != dtype:
        raise ValueError("output shape/device/dtype mismatch")
    for value in (x, *inputs):
        if value is not None and out.untyped_storage().data_ptr() == value.untyped_storage().data_ptr():
            raise ValueError("output must not share storage with an input")
    return out


def epsilon(eps):
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("epsilon must be finite and positive")
