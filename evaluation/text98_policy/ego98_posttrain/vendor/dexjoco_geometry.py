from __future__ import annotations

from typing import Literal

import torch
from scipy.spatial.transform import Rotation
from torch import Tensor

from .rotation import (
    compose_relative_rotation_6d,
    relative_rotation_6d,
    rotation_matrix_to_6d,
)


Side = Literal["left", "right"]

U82_SIDE_DIM = 41
U82_WRIST_DIM = 9
U82_PAYLOAD_DIM = 32
U82_STATE_DIM = 96
U82_ACTION_DIM = 82
U82_ARM_STATE_DIM = 14

LEFT_OFFSET = 0
RIGHT_OFFSET = U82_SIDE_DIM

DEXJOCO_ALLEGRO_RIGHT_RAW_TO_UNIDEX = tuple(range(16))
DEXJOCO_ALLEGRO_LEFT_RAW_TO_UNIDEX = (
    8,
    9,
    10,
    11,
    4,
    5,
    6,
    7,
    0,
    1,
    2,
    3,
    12,
    13,
    14,
    15,
)
ALLEGRO_UNIDEX_NATIVE_TO_FAAS = (
    5,
    7,
    8,
    9,
    10,
    12,
    13,
    14,
    15,
    17,
    18,
    19,
    1,
    0,
    2,
    3,
)
ALLEGRO_UNIDEX_SIDE_SIGN = {
    "left": (-1, 1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1, 1, 1, 1, 1),
    "right": (1,) * 16,
}


def quaternion_wxyz_to_matrix(quaternion: Tensor, eps: float = 1e-8) -> Tensor:
    """Convert normalized-or-nearly-normalized wxyz quaternions to SO(3)."""

    if quaternion.shape[-1] != 4:
        raise ValueError("quaternion_wxyz_must_end_in_4")
    norm = torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True)
    if not bool(torch.isfinite(quaternion).all()) or bool((norm <= eps).any()):
        raise ValueError("invalid_quaternion_wxyz")
    w, x, y, z = (quaternion / norm).unbind(dim=-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape((*quaternion.shape[:-1], 3, 3))


def rotation_vector_to_matrix(rotation_vector: Tensor) -> Tensor:
    """Convert an axis-angle rotation vector to SO(3) without Euler angles."""

    if rotation_vector.shape[-1] != 3:
        raise ValueError("rotation_vector_must_end_in_3")
    if not bool(torch.isfinite(rotation_vector).all()):
        raise ValueError("rotation_vector_nonfinite")
    x, y, z = rotation_vector.unbind(dim=-1)
    zero = torch.zeros_like(x)
    skew = torch.stack(
        (zero, -z, y, z, zero, -x, -y, x, zero), dim=-1
    ).reshape((*rotation_vector.shape[:-1], 3, 3))
    theta2 = (rotation_vector * rotation_vector).sum(dim=-1)
    theta = torch.sqrt(theta2)
    small = theta2 < 1e-8
    a = torch.where(
        small,
        1 - theta2 / 6 + theta2 * theta2 / 120,
        torch.sin(theta) / theta.clamp_min(1e-8),
    )
    b = torch.where(
        small,
        0.5 - theta2 / 24 + theta2 * theta2 / 720,
        (1 - torch.cos(theta)) / theta2.clamp_min(1e-8),
    )
    eye = torch.eye(3, device=rotation_vector.device, dtype=rotation_vector.dtype)
    eye = eye.expand((*rotation_vector.shape[:-1], 3, 3))
    return eye + a[..., None, None] * skew + b[..., None, None] * (skew @ skew)


def matrix_to_rotation_vector(rotation: Tensor) -> Tensor:
    """CPU deployment conversion from SO(3) to DexJoCo's absolute rotvec."""

    if rotation.shape[-2:] != (3, 3):
        raise ValueError("rotation_matrix_must_end_in_3x3")
    if not bool(torch.isfinite(rotation).all()):
        raise ValueError("rotation_matrix_nonfinite")
    device, dtype = rotation.device, rotation.dtype
    matrices = rotation.detach().cpu().double().numpy()
    values = Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_rotvec()
    values = values.reshape((*rotation.shape[:-2], 3))
    return torch.as_tensor(values, device=device, dtype=dtype)


def _side_order(side: Side) -> tuple[int, ...]:
    if side == "right":
        return DEXJOCO_ALLEGRO_RIGHT_RAW_TO_UNIDEX
    if side == "left":
        return DEXJOCO_ALLEGRO_LEFT_RAW_TO_UNIDEX
    raise ValueError(f"unsupported_dexjoco_side:{side}")


def dexjoco_allegro_to_faas(raw: Tensor, side: Side) -> tuple[Tensor, Tensor]:
    """Canonicalize DexJoCo Allegro-16, then project into frozen FAAS Core32."""

    if raw.shape[-1] != 16:
        raise ValueError("dexjoco_allegro_must_end_in_16")
    native = raw[..., list(_side_order(side))]
    signs = torch.as_tensor(ALLEGRO_UNIDEX_SIDE_SIGN[side], device=raw.device, dtype=raw.dtype)
    native = native * signs
    output = torch.zeros((*raw.shape[:-1], U82_PAYLOAD_DIM), device=raw.device, dtype=raw.dtype)
    output[..., list(ALLEGRO_UNIDEX_NATIVE_TO_FAAS)] = native
    mask = torch.zeros(U82_PAYLOAD_DIM, device=raw.device, dtype=torch.bool)
    mask[list(ALLEGRO_UNIDEX_NATIVE_TO_FAAS)] = True
    return output, mask


def faas_to_dexjoco_allegro(faas: Tensor, side: Side) -> Tensor:
    """Invert the frozen FAAS/side-order mapping for DexJoCo environment actions."""

    if faas.shape[-1] != U82_PAYLOAD_DIM:
        raise ValueError("faas_payload_must_end_in_32")
    signs = torch.as_tensor(ALLEGRO_UNIDEX_SIDE_SIGN[side], device=faas.device, dtype=faas.dtype)
    native = faas[..., list(ALLEGRO_UNIDEX_NATIVE_TO_FAAS)] / signs
    raw = torch.empty((*faas.shape[:-1], 16), device=faas.device, dtype=faas.dtype)
    raw[..., list(_side_order(side))] = native
    return raw


def _pack_state_side(output: Tensor, pose: Tensor, hand: Tensor, side: Side) -> None:
    offset = LEFT_OFFSET if side == "left" else RIGHT_OFFSET
    rotation = quaternion_wxyz_to_matrix(pose[..., 3:7])
    faas, _ = dexjoco_allegro_to_faas(hand, side)
    output[..., offset : offset + 3] = pose[..., :3]
    output[..., offset + 3 : offset + U82_WRIST_DIM] = rotation_matrix_to_6d(rotation)
    output[..., offset + U82_WRIST_DIM : offset + U82_SIDE_DIM] = faas


def _pack_action_side(
    output: Tensor,
    mask: Tensor,
    current_pose: Tensor,
    target: Tensor,
    side: Side,
) -> None:
    offset = LEFT_OFFSET if side == "left" else RIGHT_OFFSET
    current_for_action = current_pose
    while current_for_action.ndim < target.ndim:
        current_for_action = current_for_action.unsqueeze(-2)
    current_rotation = quaternion_wxyz_to_matrix(current_for_action[..., 3:7])
    target_rotation = rotation_vector_to_matrix(target[..., 3:6])
    faas, faas_mask = dexjoco_allegro_to_faas(target[..., 6:22], side)
    output[..., offset : offset + 3] = target[..., :3] - current_for_action[..., :3]
    output[..., offset + 3 : offset + U82_WRIST_DIM] = relative_rotation_6d(
        target_rotation,
        current_rotation.expand_as(target_rotation),
    )
    output[..., offset + U82_WRIST_DIM : offset + U82_SIDE_DIM] = faas
    mask[..., offset : offset + U82_WRIST_DIM] = True
    mask[..., offset + U82_WRIST_DIM : offset + U82_SIDE_DIM] = faas_mask


def dexjoco_state_to_u82(
    state: Tensor,
    *,
    robot_type: str,
) -> dict[str, Tensor]:
    """Convert a live DexJoCo proprioceptive observation into U82 state96."""

    if robot_type == "dexjoco_single_arm":
        if state.shape[-1] != 23:
            raise ValueError("dexjoco_single_arm_requires_state23")
        sides = (("right", state[..., :7], state[..., 7:23]),)
    elif robot_type == "dexjoco_dual_arm":
        if state.shape[-1] != 46:
            raise ValueError("dexjoco_dual_arm_requires_state46")
        sides = (
            ("right", state[..., :7], state[..., 14:30]),
            ("left", state[..., 7:14], state[..., 30:46]),
        )
    else:
        raise ValueError(f"unsupported_dexjoco_robot_type:{robot_type}")

    if not bool(torch.isfinite(state).all()):
        raise ValueError("dexjoco_state_nonfinite")

    state_u82 = torch.zeros(
        (*state.shape[:-1], U82_STATE_DIM), device=state.device, dtype=state.dtype
    )
    for side, pose, hand in sides:
        _pack_state_side(state_u82[..., :82], pose, hand, side)

    return {
        "observation.state": state_u82,
        "arm_joint_state_mask": torch.zeros(
            U82_ARM_STATE_DIM, device=state.device, dtype=torch.bool
        ),
        "wrist_frame_mode_id": torch.tensor(1, device=state.device, dtype=torch.long),
        "eef_target_provenance_id": torch.tensor(
            0, device=state.device, dtype=torch.long
        ),
        "effector_schema_id": torch.tensor(0, device=state.device, dtype=torch.long),
        "source_category_id": torch.tensor(2, device=state.device, dtype=torch.long),
    }


def dexjoco_to_u82(
    state: Tensor,
    action: Tensor,
    *,
    robot_type: str,
    action_is_pad: Tensor | None = None,
) -> dict[str, Tensor]:
    """Convert raw DexJoCo LeRobot state/action into the frozen U82 contract."""

    if action.ndim < 2:
        raise ValueError("dexjoco_training_action_requires_horizon")
    if robot_type == "dexjoco_single_arm":
        if state.shape[-1] != 23 or action.shape[-1] != 22:
            raise ValueError("dexjoco_single_arm_requires_state23_action22")
        sides = (("right", state[..., :7], state[..., 7:23], action[..., :22]),)
    elif robot_type == "dexjoco_dual_arm":
        if state.shape[-1] != 46 or action.shape[-1] != 44:
            raise ValueError("dexjoco_dual_arm_requires_state46_action44")
        sides = (
            ("right", state[..., :7], state[..., 14:30], action[..., :22]),
            ("left", state[..., 7:14], state[..., 30:46], action[..., 22:44]),
        )
    else:
        raise ValueError(f"unsupported_dexjoco_robot_type:{robot_type}")

    if not bool(torch.isfinite(action).all()):
        raise ValueError("dexjoco_action_nonfinite")

    converted_state = dexjoco_state_to_u82(state, robot_type=robot_type)
    action_u82 = torch.zeros((*action.shape[:-1], U82_ACTION_DIM), device=action.device, dtype=action.dtype)
    action_mask = torch.zeros_like(action_u82, dtype=torch.bool)
    for side, pose, hand, targets in sides:
        _pack_action_side(action_u82, action_mask, pose, targets, side)

    if action_is_pad is not None:
        padding = action_is_pad.to(device=action.device, dtype=torch.bool)
        if padding.shape != action.shape[:-1]:
            raise ValueError("dexjoco_action_padding_shape_mismatch")
        action_u82 = torch.where(padding[..., None], torch.zeros_like(action_u82), action_u82)
        action_mask = action_mask & ~padding[..., None]

    return {
        **converted_state,
        "action": action_u82,
        "action_mask": action_mask,
    }


def _unpack_action_side(action_u82: Tensor, current_pose: Tensor, side: Side) -> Tensor:
    offset = LEFT_OFFSET if side == "left" else RIGHT_OFFSET
    current_for_action = current_pose
    while current_for_action.ndim < action_u82.ndim:
        current_for_action = current_for_action.unsqueeze(-2)
    current_rotation = quaternion_wxyz_to_matrix(current_for_action[..., 3:7])
    delta_rotation_6d = action_u82[..., offset + 3 : offset + U82_WRIST_DIM]
    current_rotation = current_rotation.expand((*delta_rotation_6d.shape[:-1], 3, 3))
    target_rotation = compose_relative_rotation_6d(current_rotation, delta_rotation_6d)
    target_position = current_for_action[..., :3] + action_u82[..., offset : offset + 3]
    target_rotvec = matrix_to_rotation_vector(target_rotation)
    hand = faas_to_dexjoco_allegro(
        action_u82[..., offset + U82_WRIST_DIM : offset + U82_SIDE_DIM], side
    )
    return torch.cat((target_position, target_rotvec, hand), dim=-1)


def u82_to_dexjoco_policy_action(
    action_u82: Tensor,
    current_state: Tensor,
    *,
    robot_type: str,
) -> Tensor:
    """Convert denormalized U82 chunks into DexJoCo's 22D/44D policy actions."""

    if action_u82.shape[-1] != U82_ACTION_DIM:
        raise ValueError("u82_action_must_end_in_82")
    if robot_type == "dexjoco_single_arm":
        if current_state.shape[-1] != 23:
            raise ValueError("dexjoco_single_arm_current_state_must_be_23d")
        return _unpack_action_side(action_u82, current_state[..., :7], "right")
    if robot_type == "dexjoco_dual_arm":
        if current_state.shape[-1] != 46:
            raise ValueError("dexjoco_dual_arm_current_state_must_be_46d")
        right = _unpack_action_side(action_u82, current_state[..., :7], "right")
        left = _unpack_action_side(action_u82, current_state[..., 7:14], "left")
        return torch.cat((right, left), dim=-1)
    raise ValueError(f"unsupported_dexjoco_robot_type:{robot_type}")
