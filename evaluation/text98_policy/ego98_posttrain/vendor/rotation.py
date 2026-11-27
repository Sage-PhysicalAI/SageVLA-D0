from __future__ import annotations

import torch
from torch import Tensor


def rotation_matrix_to_6d(rotation: Tensor) -> Tensor:
    """Encode SO(3) using its first two columns in column-major order."""

    if rotation.shape[-2:] != (3, 3):
        raise ValueError("rotation must end with shape (3, 3)")
    return torch.cat((rotation[..., :, 0], rotation[..., :, 1]), dim=-1)


def rotation_6d_to_matrix(rotation_6d: Tensor, eps: float = 1e-8) -> Tensor:
    """Decode a continuous 6D rotation with Gram--Schmidt projection."""

    if rotation_6d.shape[-1] != 6:
        raise ValueError("rotation_6d must end with dimension 6")
    first, second = rotation_6d[..., :3], rotation_6d[..., 3:6]
    first_norm = torch.linalg.vector_norm(first, dim=-1, keepdim=True)
    if not bool(torch.isfinite(rotation_6d).all()) or bool((first_norm <= eps).any()):
        raise ValueError("rotation_6d first axis is invalid")
    x_axis = first / first_norm
    second = second - (x_axis * second).sum(dim=-1, keepdim=True) * x_axis
    second_norm = torch.linalg.vector_norm(second, dim=-1, keepdim=True)
    if bool((second_norm <= eps).any()):
        raise ValueError("rotation_6d axes are degenerate")
    y_axis = second / second_norm
    z_axis = torch.linalg.cross(x_axis, y_axis, dim=-1)
    return torch.stack((x_axis, y_axis, z_axis), dim=-1)


def relative_rotation_6d(target_rotation: Tensor, current_rotation: Tensor) -> Tensor:
    """Return Rot6D(R_target @ R_current.T); never subtract rotations."""

    if target_rotation.shape != current_rotation.shape:
        raise ValueError("target/current rotation shape mismatch")
    relative = target_rotation @ current_rotation.transpose(-1, -2)
    return rotation_matrix_to_6d(relative)


def compose_relative_rotation_6d(current_rotation: Tensor, relative_6d: Tensor) -> Tensor:
    """Recover R_target = R_relative @ R_current for deployment."""

    relative = rotation_6d_to_matrix(relative_6d)
    if relative.shape != current_rotation.shape:
        raise ValueError("current/relative rotation shape mismatch")
    return relative @ current_rotation
