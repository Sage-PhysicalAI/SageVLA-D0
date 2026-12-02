"""Finite TCP poses and bounded Cartesian target changes."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..protocol import array


def pose_array(value):
    pose = array(value, (7,)).astype(np.float32, copy=True)
    norm = np.linalg.norm(pose[3:])
    if norm <= 1e-8:
        raise ValueError("TCP quaternion must be nonzero")
    pose[3:] /= norm
    return pose


def rotation(pose):
    return Rotation.from_quat(pose[3:], scalar_first=True)


def clamp_ee_delta(previous, target, *, translation_limit=0.005, rotation_limit=0.05):
    previous, target = pose_array(previous), pose_array(target)
    displacement = target[:3] - previous[:3]
    length = np.linalg.norm(displacement)
    if length > translation_limit:
        displacement *= translation_limit / length
    start = rotation(previous)
    delta = (rotation(target) * start.inv()).as_rotvec()
    angle = np.linalg.norm(delta)
    if angle > rotation_limit:
        delta *= rotation_limit / angle
    end = Rotation.from_rotvec(delta) * start
    return np.r_[previous[:3] + displacement, end.as_quat(scalar_first=True)].astype(np.float32)
