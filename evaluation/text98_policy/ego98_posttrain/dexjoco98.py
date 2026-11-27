"""Raw DexJoCo observation/target and simulator-controller conversions for98D."""

import torch
from torch import Tensor

from .layout98 import EEF_FAAS
from .vendor.dexjoco_geometry import (
    ALLEGRO_UNIDEX_NATIVE_TO_FAAS,
    dexjoco_state_to_u82,
    dexjoco_to_u82,
    u82_to_dexjoco_policy_action,
)


def _reorder(values: Tensor, width: int) -> Tensor:
    result = values.new_zeros((*values.shape[:-1], 98))
    if values.shape[-1] != width:
        raise ValueError("legacy_adapter_width_mismatch")
    for old, new, length in EEF_FAAS:
        result[..., new : new + length] = values[..., old : old + length]
    return result


def state98(state: Tensor, robot_type: str) -> dict[str, Tensor]:
    old = dexjoco_state_to_u82(state, robot_type=robot_type)["observation.state"]
    values = _reorder(old, 96)
    mask = torch.zeros_like(values, dtype=torch.bool)
    sides = ("right",) if robot_type == "dexjoco_single_arm" else ("left", "right")
    for side in sides:
        eef, hand = (16, 34) if side == "left" else (25, 66)
        mask[..., eef : eef + 9] = True
        mask[..., [hand + i for i in ALLEGRO_UNIDEX_NATIVE_TO_FAAS]] = True
    return {"observation.state": values, "state_mask": mask}


def training98(
    state: Tensor, action: Tensor, robot_type: str, action_is_pad: Tensor | None = None
) -> dict[str, Tensor]:
    old = dexjoco_to_u82(state, action, robot_type=robot_type, action_is_pad=action_is_pad)
    return {
        **state98(state, robot_type),
        "action": _reorder(old["action"], 82),
        "action_mask": _reorder(old["action_mask"], 82),
    }


def simulator_action(action: Tensor, current_state: Tensor, robot_type: str) -> Tensor:
    """Consume physical98D EEF/FAAS chunks after task-specific denormalization."""
    if action.shape[-1] != 98 or not bool(torch.isfinite(action).all()):
        raise ValueError("invalid_physical_action98")
    old = action.new_zeros((*action.shape[:-1], 82))
    for start, new, length in EEF_FAAS:
        old[..., start : start + length] = action[..., new : new + length]
    return u82_to_dexjoco_policy_action(old, current_state, robot_type=robot_type)
