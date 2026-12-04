"""Source-native state text, camera order and image preprocessing for the frozen Sys1 student."""

from collections import OrderedDict

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROLES = {
    "FMB": ["image_side_1", "image_wrist_1", "image_wrist_2"],
    "ManuFacet": ["view1", "hand"],
    "RH20T": ["cam_1", "eye_in_hand", "cam_2"],
}


def normalize_state(state, mask, stats, *, scale_floor=False):
    info = stats["observation.state"]
    mean, std, count = (np.asarray(info[k], np.float32) for k in ("mean", "std", "count"))
    if any(x.shape != (98,) for x in (mean, std, count)) or np.any(count[mask] <= 0):
        raise ValueError("Invalid active state normalization")
    if scale_floor:
        std = std.copy()
        std[16:34] = np.maximum(std[16:34], np.tile([0.01] * 3 + [0.05] * 6, 2))
    result = np.where(mask, (state - mean) / (std + 1e-6), 0).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite normalized state98")
    return result


def semantic_condition(name, roles, cfg=None):
    """Same field order and literal source meanings as original v190/v207 condition_text."""
    fmb = name == "FMB"
    manu = name == "ManuFacet"
    values = [
        ("Output", "joints_eef_faas" if fmb else "eef_faas" if manu else "eef"),
        (
            "Requested blocks",
            "joints,eef_right,faas_right" if fmb else "eef_right,faas_right" if manu else "eef_right",
        ),
        ("Embodiment", "franka_panda" if fmb else "UR_native_gripper" if manu else f"RH20T_cfg{cfg}"),
        ("Joint schema", "fmb-q7-native-order" if fmb else "none"),
        (
            "Hands",
            "left=none,right="
            + (
                "fmb_software_gripper_latch"
                if fmb
                else "manufacet_measured_gripper_scalar"
                if manu
                else "none"
            ),
        ),
        ("Target semantics", "source_native_per_block" if fmb else "future_measured_state"),
        ("Joint action", "measured_future_absolute" if fmb else "not_applicable"),
        (
            "Joint units",
            "radian" if fmb else "native gripper scalar at future offsets1to50" if manu else "not_applicable",
        ),
        ("EEF action", "delta_xyz_relative_rot6d"),
        ("EEF frame", "source_fixed_frame_delta" if manu else "robot_base_delta"),
        (
            "EEF point",
            "published_FrankaState.O_T_EE_recorded_EE_no_extra_TCP_offset"
            if fmb
            else "published point with UR meter rotvec identity-sign defaults and unbound historical calibration"
            if manu
            else "published calibrated TCP in robot base; single arm assigned right EEF slots",
        ),
        ("Rotation", "rot6d"),
        ("Hand action", "absolute_native_scalar" if fmb or manu else "not_applicable"),
        ("Observed cameras", ",".join(roles)),
    ]
    if fmb:
        values.append(
            (
                "Block target streams",
                "joints=future_measured_joint_t_plus1_to50,eef_right=future_measured_pose_relative_t_plus1_to50,faas_right=native_gripper_command_t_to49",
            )
        )
    return "; ".join(f"{key}: {value}" for key, value in values) + "."


class VideoFrames:
    """Bounded decoded-frame cache; exact encoded ordinal, never nearest future frame."""

    def __init__(self, max_frames=256):
        self.frames = OrderedDict()
        self.captures = OrderedDict()
        self.max_frames = max_frames
        cv2.setNumThreads(1)

    def read(self, path, index):
        index = int(index)
        key = (path, index)
        if key in self.frames:
            self.frames.move_to_end(key)
            return self.frames[key]
        if path not in self.captures:
            while len(self.captures) >= 3:
                _, old = self.captures.popitem(last=False)
                old.release()
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise ValueError(f"Cannot open actual camera video: {path}")
            self.captures[path] = cap
        self.captures.move_to_end(path)
        cap = self.captures[path]
        if not 0 <= index < int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError(f"Invalid frame {index}: {path}")
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index and not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise ValueError("Video seek failed")
        ok, frame = cap.read()
        if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index + 1:
            raise ValueError(f"Video ordinal mismatch: {path}:{index}")
        image = torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
        # Exactly original FMB/Manu prepare_media resize arithmetic.
        image = F.interpolate(
            image[None].to(torch.float64) / 255, size=(224, 224), mode="bilinear", align_corners=False
        )[0].float()
        self.frames[key] = image
        while len(self.frames) > self.max_frames:
            self.frames.popitem(last=False)
        return image
