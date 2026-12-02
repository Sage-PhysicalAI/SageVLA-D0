"""Base-axis relative poses in xyz/wxyz."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation


def rotation_matrix(pose):
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape[-1] != 7 or not np.isfinite(pose).all():
        raise ValueError("Expected finite xyz+wxyz poses")
    q = pose[..., 3:]
    if (np.linalg.norm(q, axis=-1) < 1e-8).any():
        raise ValueError("Invalid quaternion")
    return Rotation.from_quat(q[..., [1, 2, 3, 0]]).as_matrix()


def pack_quaternion(xyz, matrix):
    quaternion = Rotation.from_matrix(matrix).as_quat(canonical=True)[..., [3, 0, 1, 2]]
    return np.concatenate((xyz, quaternion), -1)


def base_relative_pose(pose, reference):
    pose, reference = np.asarray(pose), np.asarray(reference)
    inverse = np.swapaxes(rotation_matrix(reference), -1, -2)
    return pack_quaternion(pose[..., :3] - reference[..., :3], rotation_matrix(pose) @ inverse)


def cache_metadata(age, observation_pose, reference_pose):
    """Return the cache age in Sys1 periods and the cache pose in decision-relative base axes."""
    age = np.asarray(age)
    if not np.isfinite(age).all() or (age < 0).any():
        raise ValueError("Cache age must be finite and nonnegative")
    pose = base_relative_pose(observation_pose, reference_pose)
    return np.concatenate(((age * 10)[..., None], pose), axis=-1).astype(np.float32)


def unit_quaternion(q):
    norm = q.norm(dim=-1, keepdim=True)
    if not torch.isfinite(q).all() or (norm < 1e-8).any():
        raise ValueError("Invalid quaternion in Sys1 trajectory")
    q = q / norm
    return torch.where(q[..., :1] < 0, -q, q)


def conjugate(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def multiply(a, b):
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    av, bv = torch.broadcast_tensors(av, bv)
    return torch.cat(
        (aw * bw - (av * bv).sum(-1, keepdim=True), aw * bv + bw * av + torch.linalg.cross(av, bv)), -1
    )


def compose(reference, local):
    qr, ql = unit_quaternion(reference[..., 3:]), unit_quaternion(local[..., 3:])
    return torch.cat((reference[..., :3] + local[..., :3], unit_quaternion(multiply(ql, qr))), -1)


def relative(reference, target):
    inverse = conjugate(unit_quaternion(reference[..., 3:]))
    return torch.cat(
        (
            target[..., :3] - reference[..., :3],
            unit_quaternion(multiply(unit_quaternion(target[..., 3:]), inverse)),
        ),
        -1,
    )
