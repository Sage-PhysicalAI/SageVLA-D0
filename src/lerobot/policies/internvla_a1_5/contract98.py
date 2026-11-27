"""A1.5 Ego mixed-pretraining 98/98 contract (state98/action98, Rot6D v3).

Dual width-routing (user-confirmed 2026-09-23): DexJoCo experiments stay on
82/96; the A1.5 Ego pretraining line uses THIS 98/98 contract. Never share
loader, checkpoint, optimizer, or formal run with the 82/96 route.

Layout (state == action width, horizon 50):
  [0, 16)   stock joint region: per-robot official reorder placement
            (left joints, left gripper, right joints, right gripper with
            per-robot zero holes). The universal stock dead zone [16,32)
            is removed. Per-robot placement comes from the stock A1.5
            dataset schemas (joint_schema_ref).
  [16, 34)  EEF block: left xyz@16-18 + Rot6D@19-24,
                       right xyz@25-27 + Rot6D@28-33.
            state: absolute pose (frame per source contract).
            action: translation delta + relative rotation vs observation t
            (R_delta = R_target @ R_current.T; decode then compose).
  [34, 98)  FAAS Core32 hand block: left@34-65, right@66-97, absolute.

Rotation is Rot6D everywhere. Sources fill what they have; per-dim masks plus
meta fields describe availability. Normalization excludes mask=false dims.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

CONTRACT = "a15-ego-pretrain-state98-action98-rot6d-v3"
HORIZON = 50
STATE_DIM = 98
ACTION_DIM = 98

STOCK_JOINTS = (0, 16)
EEF_LEFT = (16, 25)      # xyz 16-18, rot6d 19-24
EEF_RIGHT = (25, 34)     # xyz 25-27, rot6d 28-33
FAAS_LEFT = (34, 66)
FAAS_RIGHT = (66, 98)

FRAMES = {"camera_delta": 0, "robot_base_delta": 1}
MIN_SEGMENT = 51

# Per-robot stock placements, copied from the official A1.5 dataset schemas
# (dataset_schemas/configs). Each spec: [src_start, src_end, dst_start, dst_end]
# applied to the source's native concatenated joint+gripper vector; gaps stay
# zero with mask=false. Extend from the official YAML registry, never invent.
STOCK_PLACEMENTS = {
    "franka": [[0, 7, 0, 7], [7, 8, 7, 8]],                    # 7 joints + gripper
    "frankarobotiq": [[0, 7, 0, 7], [7, 8, 7, 8]],
    "split_aloha": [[0, 6, 0, 6], [6, 7, 7, 8], [7, 13, 8, 14], [13, 14, 15, 16]],
    "arx_ac_one": [[0, 6, 0, 6], [6, 7, 7, 8], [7, 13, 8, 14], [13, 14, 15, 16]],
    "arx_lift2": [[0, 6, 0, 6], [6, 7, 7, 8], [7, 13, 8, 14], [13, 14, 15, 16]],
    "piper": [[0, 6, 0, 6], [6, 7, 7, 8], [7, 13, 8, 14], [13, 14, 15, 16]],
    "genie1": [[0, 7, 0, 7], [14, 15, 7, 8], [7, 14, 8, 15], [15, 16, 15, 16]],
}


def apply_stock_placement(native: np.ndarray, schema: str):
    """Map a native joint+gripper vector into the [0,16) stock region.

    Returns (vector16, mask16). Native vectors longer than the schema covers
    (e.g. extra torso dims) must be handled by the source adapter BEFORE this
    call; this function never guesses.
    """
    if schema not in STOCK_PLACEMENTS:
        raise ValueError(f"unknown_joint_schema:{schema}")
    out = np.zeros(16)
    mask = np.zeros(16, dtype=bool)
    for s0, s1, d0, d1 in STOCK_PLACEMENTS[schema]:
        if s1 > native.shape[0]:
            raise ValueError(f"native_too_short_for_schema:{schema}:{native.shape}")
        out[d0:d1] = native[s0:s1]
        mask[d0:d1] = True
    return out, mask


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    """Quaternion (w,x,y,z) to rotation matrix. Sign-invariant by construction:
    R(q) == R(-q), so source-side q/-q alternation is harmless here."""
    q = np.asarray(q, dtype=np.float64)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if not np.isfinite(n).all() or (n <= 1e-8).any():
        raise ValueError("invalid_quaternion_norm")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Fixed-axis RPY (xyz order, radians) -> rotation matrix.
    The exact convention MUST come from the source contract's
    raw_rotation_convention field; this is the RoboMIND-documented form."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def matrix_to_rot6d(R: np.ndarray) -> np.ndarray:
    """First two matrix columns, flattened: the continuous 6D rotation."""
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def rot6d_to_matrix(x: np.ndarray) -> np.ndarray:
    a, b = x[..., :3], x[..., 3:]
    na = np.linalg.norm(a, axis=-1, keepdims=True)
    if (na <= 1e-6).any():
        raise ValueError("degenerate_rot6d_first_column")
    a = a / na
    b = b - (a * b).sum(-1, keepdims=True) * a
    nb = np.linalg.norm(b, axis=-1, keepdims=True)
    if (nb <= 1e-6).any():
        raise ValueError("degenerate_rot6d_second_column")
    b = b / nb
    return np.stack([a, b, np.cross(a, b)], axis=-1)


@dataclass(frozen=True)
class SourceContract98:
    """Per-source admission contract for the 98/98 route."""
    source_id: str
    source_version: str
    route: str                       # a1 | agibotworld | galaxea | robomind | egoverse_robot | egoverse_human
    joint_schema: str                # key of STOCK_PLACEMENTS; "none" for human
    eef_frame: str                   # camera_delta | robot_base_delta
    eef_point: str                   # official TCP provenance string
    raw_rotation_convention: str     # quat_wxyz | quat_xyzw | rpy_xyz | none
    has_eef_left: bool
    has_eef_right: bool
    has_faas_left: bool
    has_faas_right: bool
    hand_profile_left: str = "none"  # accepted profile whitelist applies
    hand_profile_right: str = "none"
    camera_mapping: dict = field(default_factory=dict)
    calibration_reference: str = ""
    review_reference: str = ""
    approved: bool = False
    timestamps_verified: bool = False

    def validate(self):
        if self.eef_frame not in FRAMES:
            raise ValueError("invalid_eef_frame")
        if self.route == "egoverse_human" and self.eef_frame != "camera_delta":
            raise ValueError("human_route_requires_camera_delta")
        if self.route != "egoverse_human" and self.eef_frame != "robot_base_delta":
            raise ValueError("robot_route_requires_robot_base_delta")
        if self.joint_schema != "none" and self.joint_schema not in STOCK_PLACEMENTS:
            raise ValueError("unknown_joint_schema")
        if not self.approved or not self.timestamps_verified:
            raise ValueError("source_not_reviewed")
        for v in (self.eef_point, self.calibration_reference, self.review_reference):
            if not v or v.lower() in {"unknown", "pending"}:
                raise ValueError("unresolved_source_metadata")
        return True


def compose_eef_action(abs_targets: np.ndarray, current: np.ndarray):
    """Absolute EEF targets [H, 9(3+6)] + current absolute EEF [9]
    -> delta action [H, 9]: translation delta and relative Rot6D
    (R_delta = R_target @ R_current.T), all against the observation frame."""
    t_tgt = abs_targets[..., :3]
    R_tgt = rot6d_to_matrix(abs_targets[..., 3:9])
    R_cur = rot6d_to_matrix(current[3:9])
    out = np.empty_like(abs_targets)
    out[..., :3] = t_tgt - current[:3]
    out[..., 3:9] = matrix_to_rot6d(R_tgt @ R_cur.T)
    return out


def stats_scope(sc: SourceContract98) -> dict:
    sc.validate()
    return {
        "contract": CONTRACT,
        "source_id": sc.source_id, "source_version": sc.source_version,
        "route": sc.route, "joint_schema": sc.joint_schema,
        "eef_frame": sc.eef_frame, "eef_point": sc.eef_point,
        "raw_rotation_convention": sc.raw_rotation_convention,
        "hand_profiles": [sc.hand_profile_left, sc.hand_profile_right],
    }
