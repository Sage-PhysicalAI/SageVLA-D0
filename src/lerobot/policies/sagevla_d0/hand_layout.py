"""Sys1 arm and hand slots shared by training and deployment."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HandLayout:
    name: str
    arm_slots: tuple[int, ...]
    hand_slots: tuple[int, ...]
    sdk_limits_rad: tuple[float, ...] | None = None

    @property
    def active_slots(self) -> list[int]:
        return list(self.arm_slots + self.hand_slots)

    def to_radians(self, positions) -> np.ndarray:
        values = np.asarray(positions, dtype=np.float64)
        if values.shape[-1:] != (len(self.hand_slots),) or not np.isfinite(values).all():
            raise ValueError(f"Expected {len(self.hand_slots)} finite {self.name} positions")
        if self.sdk_limits_rad is None:
            return values
        if ((values < 0) | (values > 1000)).any():
            raise ValueError("Expected Revo2 positions in SDK units [0, 1000]")
        return values / 1000 * self.sdk_limits_rad

    def identity(self) -> dict:
        return {
            "hand": self.name,
            "arm_slots": list(self.arm_slots),
            "hand_slots": list(self.hand_slots),
        }


HAND_LAYOUTS = {
    "revo2": HandLayout(
        "revo2",
        tuple(range(25, 32)),
        (68, 67, 72, 77, 82, 87),
        (1.0472, 1.5184, 1.4661, 1.4661, 1.4661, 1.4661),
    ),
    "wuji": HandLayout(
        "wuji",
        tuple(range(16, 23)),
        tuple(slot for finger in range(5) for slot in range(35 + 5 * finger, 39 + 5 * finger)),
    ),
}


def validate_layout(recorded: dict, *, hand: str, arm_slots, hand_slots) -> None:
    """Compare layout fields when supplied by an index or checkpoint."""
    for field, value in (("hand", hand), ("arm_slots", list(arm_slots)), ("hand_slots", list(hand_slots))):
        if field in recorded and recorded[field] != value:
            raise ValueError(f"Configured {field} differs from the recorded hand layout")
