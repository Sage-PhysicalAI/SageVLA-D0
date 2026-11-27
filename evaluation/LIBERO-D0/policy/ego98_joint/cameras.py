"""Explicit scene-camera aliases, matching the reference DexJoCo schema."""

SCENE_ALIASES = (
    "observation.images.random_camera",
    "observation.images.ego",
    "observation.images.ego_right",
    "observation.images.front",
)


def camera_order(robot_type: str, available_keys) -> tuple[str, ...]:
    """Return scene then wrist(s), rejecting ambiguity and unknown cameras."""
    available = set(available_keys)
    scene = [key for key in SCENE_ALIASES if key in available]
    if len(scene) != 1:
        raise ValueError("missing_or_ambiguous_scene_camera")
    wrists = {
        "dexjoco_single_arm": ("observation.images.wrist",),
        "dexjoco_dual_arm": ("observation.images.wrist_left", "observation.images.wrist_right"),
    }[robot_type]
    ordered = (scene[0], *wrists)
    if set(ordered) != available:
        raise ValueError("missing_wrist_or_unknown_camera")
    return ordered
