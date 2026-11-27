"""DexJoCo layout bridge; geometry stays in the existing Rot6D/Allegro adapter.

All inputs here are physical, denormalized values. This module does not load a
checkpoint or change a policy's tensor widths. It supports the EEF controller.
"""

import math
from collections.abc import Sequence

# (legacy offset, ego98 offset, length): left/right EEF then left/right FAAS.
EEF_FAAS = ((0, 16, 9), (41, 25, 9), (9, 34, 32), (50, 66, 32))
ARM_STATE = ((82, 0, 7), (89, 8, 7))


def _values(values: Sequence[float], width: int) -> list[float]:
    if len(values) != width:
        raise ValueError(f"expected_width_{width}")
    result = [float(value) for value in values]
    if not all(math.isfinite(value) for value in result):
        raise ValueError("nonfinite_values")
    return result


def _mask(mask: Sequence[bool], width: int) -> list[bool]:
    if len(mask) != width or any(type(value) is not bool for value in mask):
        raise ValueError(f"expected_boolean_mask_{width}")
    return list(mask)


def _pack(values: list[float], mask: list[bool], blocks: tuple) -> tuple[list[float], list[bool]]:
    result, active = [0.0] * 98, [False] * 98
    for old, new, length in blocks:
        for index in range(length):
            active[new + index] = mask[old + index]
            result[new + index] = values[old + index] if mask[old + index] else 0.0
    return result, active


def pack_state98(state96: Sequence[float], mask96: Sequence[bool]) -> tuple[list[float], list[bool]]:
    """Reorder legacy state96; unavailable arm joints remain zero and masked."""
    return _pack(_values(state96, 96), _mask(mask96, 96), EEF_FAAS + ARM_STATE)


def pack_action98(action82: Sequence[float], mask82: Sequence[bool]) -> tuple[list[float], list[bool]]:
    """Place an EEF/FAAS target in 98 slots without inventing arm-joint targets."""
    return _pack(_values(action82, 82), _mask(mask82, 82), EEF_FAAS)


def unpack_eef_action82(action98: Sequence[float], mask98: Sequence[bool]) -> list[float]:
    """Extract targets for the existing relative-Rot6D DexJoCo EEF decoder."""
    values, mask = _values(action98, 98), _mask(mask98, 98)
    if any(mask[:16]):
        raise ValueError("joint_action_requires_a_separate_controller")
    result = [0.0] * 82
    for old, new, length in EEF_FAAS:
        for index in range(length):
            result[old + index] = values[new + index] if mask[new + index] else 0.0
    return result
