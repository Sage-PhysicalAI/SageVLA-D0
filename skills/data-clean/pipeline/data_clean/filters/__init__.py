"""Static rule catalog. Parameters and defaults are validated before execution."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RuleSpec:
    stage: str
    defaults: dict
    required: tuple[str, ...] = ()
    actions: tuple[str, ...] = ("drop_episode", "drop_invalid_frames")


SOFT = ("drop_episode", "drop_redundant_frames")
REGISTRY = {
    "required_fields": RuleSpec("base", {}, actions=("drop_episode",)),
    "numeric_validity": RuleSpec("base", {"fields": "required", "max_invalid_fraction": 1.0}),
    "timestamps": RuleSpec("base", {"tolerance_s": 0.001}, actions=("drop_episode", "drop_invalid_frames")),
    "camera_count": RuleSpec("base", {"min_count": 1, "required": []}, actions=("drop_episode",)),
    "gripper_transition": RuleSpec("motion", {"before_frames": 2, "after_frames": 2}, ("signal", "abs_step_threshold"), ("protect_redundancy",)),
    "stationary_frames": RuleSpec("motion", {"min_duration_s": 0.5, "keep_frames": 1, "guard_signals": [], "guard_max_abs_step": 0.0}, ("signal", "max_abs_step"), (*SOFT, "report")),
    "bounded_boundary_static": RuleSpec("motion", {"min_duration_s": 0.5, "keep_frames": 1, "guard_signals": [], "guard_max_abs_step": 0.0, "guard_max_span": 0.0}, ("signal", "max_abs_step", "max_span"), (*SOFT, "report")),
    "robust_boundary_static": RuleSpec("motion", {"min_duration_s": 0.5, "keep_frames": 5, "median_window": 9, "boundaries": "both"}, ("signals",), ("drop_redundant_frames", "report")),
    "boundary_static": RuleSpec("motion", {"min_duration_s": 0.5, "keep_frames": 1, "guard_signals": [], "guard_max_abs_step": 0.0, "boundaries": "both"}, ("signal", "max_abs_step"), (*SOFT, "report")),
    "interior_static": RuleSpec("motion", {"min_duration_s": 1.0, "keep_frames": 1, "guard_signals": [], "guard_max_abs_step": 0.0}, ("signal", "max_abs_step"), SOFT),
    "static_episode": RuleSpec("motion", {"min_moving_fraction": 0.01}, ("signal", "max_abs_step"), ("drop_episode",)),
    "low_variance": RuleSpec("motion", {"aggregation": "any"}, ("signal", "min_std"), ("drop_episode",)),
    "signal_health": RuleSpec("motion", {"zero_tolerance": 1e-8, "min_zero_duration_s": 0.1, "min_std": 1e-5, "check": "zero_or_flat", "companion_signal": None, "companion_min_std": 0.01}, ("signal",), ("drop_episode", "drop_invalid_frames", "report")),
    "constant_nonzero_signal": RuleSpec("motion", {"max_abs_step": 0.0, "zero_tolerance": 1e-6, "min_duration_s": 10.0, "min_companion_range": 0.2}, ("signal", "companion_signal"), ("report", "drop_episode", "drop_invalid_frames")),
    "zero_episode_signal": RuleSpec("motion", {"zero_tolerance": 1e-6}, ("signal",), ("drop_episode", "report")),
    "eef_joint_consistency": RuleSpec("motion", {"max_eef_std": 0.001, "min_joint_std": 0.01, "zero_tolerance": 1e-8, "check": "eef_static_joints_moving"}, ("eef_signal", "joint_signal"), ("drop_episode",)),
    "spike": RuleSpec("signal", {"median_window": 5, "savgol_window": 7, "polyorder": 2, "edge": "exclude", "short_sequence": "unable", "normalize_time": False}, ("signal", "residual_threshold", "second_threshold", "third_threshold"), ("drop_episode", "drop_invalid_frames", "report")),
    "alignment": RuleSpec("signal", {"median_window": 5, "savgol_window": 7, "polyorder": 2, "lag_search": [-5, 5], "allowed_lag": [0, 2], "min_da": 0.7, "epsilon": 1e-6, "min_samples": 8, "min_correlation": 0.0}, ("state_signal", "action_signal", "action_semantics"), ("drop_episode", "report")),
    "extreme": RuleSpec("signal", {"alpha": 1.5, "min_samples": 100, "max_samples": 100000, "zero_range": "skip", "exclude_dims": [], "cache": None}, ("signal",)),
    "black_frame": RuleSpec("video", {"cameras": "all", "dark_pixel_threshold": 10, "min_dark_fraction": 0.98, "aggregation": "any_required_camera", "min_valid_cameras": 1, "detection_width": 160, "detection_height": 120}),
    "blur_frame": RuleSpec("video", {"cameras": "all", "min_laplacian_variance": 30.0, "aggregation": "any_required_camera", "min_valid_cameras": 1, "detection_width": 160, "detection_height": 120}),
    "decode_failure": RuleSpec("video", {"cameras": "all", "aggregation": "any_required_camera", "min_valid_cameras": 1, "detection_width": 160, "detection_height": 120}),
    "visual_static": RuleSpec("video", {"cameras": "all", "max_mean_difference": 1.0, "min_duration_s": 1.0, "aggregation": "any_required_camera", "min_valid_cameras": 1, "detection_width": 160, "detection_height": 120, "guard_signals": [], "guard_max_abs_step": 0.0}, ("signal", "max_abs_step"), SOFT),
}


def evaluate(context, rule):
    stage = REGISTRY[rule["name"]].stage
    if stage == "base":
        from .validity import evaluate as function
    elif stage == "motion":
        from .motion import evaluate as function
    elif stage == "signal":
        from .signal import evaluate as function
    else:
        raise ValueError("Video rules are evaluated by the shared video traversal")
    return function(context, rule)
