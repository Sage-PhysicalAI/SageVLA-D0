"""Name-based Bench2Dex Sharpa bridge. Physical radians, no normalization.

Uses the existing EgoVerse Wave anatomical Core32 slots. State retains all
observed joints; action supervises only the benchmark's actuator-active joints.
No import of legacy hash-producing provenance modules is necessary.
"""
from __future__ import annotations

import math

ROBOT = "multi_iiwa7_with_sharpa"
WAVE_NAMES = (
    "thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP",
    "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
    "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
    "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
    "pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP",
)
WAVE_SLOTS = (0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24)
INACTIVE_ROLES = {"thumb_MCP_AA", "pinky_CMC"}


def canonical_mapping():
    result = {}
    for side, arm_prefix, hand_prefix, arm_start, hand_start in (
        ("left", "", "left_", 0, 34),
        ("right", "multi_", "multi_right_", 8, 66),
    ):
        for i in range(7):
            result[f"{arm_prefix}A{i + 1}"] = (arm_start + i, True)
        for name, slot in zip(WAVE_NAMES, WAVE_SLOTS):
            result[hand_prefix + name] = (hand_start + slot, name not in INACTIVE_ROLES)
    return result


class Sharpa98:
    def __init__(self, joint_names, active_joint_names, *, robot_key=ROBOT):
        if robot_key != ROBOT:
            raise ValueError("unqualified robot profile")
        mapping = canonical_mapping()
        self.names = tuple(joint_names)
        if len(self.names) != 58 or len(set(self.names)) != 58 or set(self.names) != set(mapping):
            raise ValueError("runtime joint names differ from qualified Sharpa58 schema")
        expected = {name for name, (_, active) in mapping.items() if active}
        if len(active_joint_names) != 54 or set(active_joint_names) != expected:
            raise ValueError("actuator-active names differ from benchmark Sharpa54")
        self.slots = tuple(mapping[name][0] for name in self.names)
        self.active = tuple(mapping[name][1] for name in self.names)
        self.state_mask = tuple(i in self.slots for i in range(98))
        active_slots = {slot for slot, active in zip(self.slots, self.active) if active}
        self.action_mask = tuple(i in active_slots for i in range(98))

    @staticmethod
    def values(values, width):
        values = tuple(float(x) for x in values)
        if len(values) != width or not all(math.isfinite(x) for x in values):
            raise ValueError("wrong width or nonfinite physical joint values")
        return values

    def pack(self, native, *, action=False):
        native = self.values(native, 58)
        result = [0.0] * 98
        for value, slot, active in zip(native, self.slots, self.active):
            if not action or active:
                result[slot] = value
        return result, self.action_mask if action else self.state_mask

    def unpack_action(self, action98, *, active_only=False):
        values = self.values(action98, 98)
        # Inactive targets follow the upstream active->full zero-fill policy.
        return [values[slot] if active else 0.0
                for slot, active in zip(self.slots, self.active)
                if active or not active_only]
