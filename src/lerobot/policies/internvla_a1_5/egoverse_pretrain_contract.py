"""Independent mixed-pretraining boundary. Never infer semantics from tensor width.

Prepared views store ABSOLUTE EEF targets. Convert the whole queried horizon
against the observation at t, not each target against its own future state.
No raw-source field aliases, FK, sign fixes, or gripper calibration are guessed.
"""
from dataclasses import MISSING, dataclass, fields
import math

import torch
from torch import Tensor, nn

CONTRACT = "a15-ego-pretrain-state96-action82-rot6d-v1"
FRAMES = {"camera_delta": 0, "robot_base_delta": 1}


@dataclass(frozen=True)
class SourceContract:
    source_id: str
    source_version: str
    source_family: str
    frame_mode: str
    frame_definition: str
    target_provenance: str
    raw_action_semantics: str
    raw_rotation_convention: str
    gripper_convention: str
    hand_profiles: tuple[str, str]
    effector_kinds: tuple[str, str]
    recorded_fps: float
    effective_fps: float
    resampling_policy: str
    camera_mapping: dict[str, str]
    calibration_reference: str
    review_reference: str
    approved: bool = False
    contract: str = CONTRACT
    prepared_target_semantics: str = "absolute_eef_xyz_rot6d_and_absolute_hand"
    rotation_representation: str = "columns_rot6d_relative_target_times_current_transpose"
    length_unit: str = "m"
    joint_unit: str = "rad"
    temporal_policy: str = "native_fps_h50"
    timestamps_verified: bool = False

    @classmethod
    def from_dict(cls, raw: dict):
        allowed = {f.name for f in fields(cls)}
        values = {k: v for k, v in raw.items() if k in allowed}
        required = {f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING}
        missing = sorted(required - values.keys())
        if missing:
            raise ValueError(f"missing_source_contract_fields:{missing}")
        for key in ("hand_profiles", "effector_kinds"):
            if key in values:
                values[key] = tuple(values[key])
        return cls(**values)

    def validate(self):
        if self.contract != CONTRACT or self.frame_mode not in FRAMES:
            raise ValueError("foreign_egoverse_contract_or_frame")
        if self.source_family not in {"human", "robot"}:
            raise ValueError("invalid_source_family")
        if not self.approved or not self.timestamps_verified:
            raise ValueError("source_semantics_or_timestamps_not_reviewed")
        for value in (self.source_id, self.source_version, self.frame_definition,
                      self.target_provenance, self.raw_action_semantics,
                      self.raw_rotation_convention, self.gripper_convention,
                      self.calibration_reference, self.review_reference):
            if not value or value.lower() in {"unknown", "pending", "todo"}:
                raise ValueError("unresolved_source_metadata")
        if (self.prepared_target_semantics != "absolute_eef_xyz_rot6d_and_absolute_hand"
                or self.rotation_representation != "columns_rot6d_relative_target_times_current_transpose"
                or self.length_unit != "m" or self.joint_unit != "rad"):
            raise ValueError("incompatible_prepared_representation_or_units")
        if self.temporal_policy != "native_fps_h50":
            raise ValueError("resampled_temporal_policy_requires_separate_review")
        if (not math.isfinite(self.recorded_fps) or not math.isfinite(self.effective_fps)
                or self.recorded_fps <= 0 or self.effective_fps != self.recorded_fps
                or self.resampling_policy != "none"):
            raise ValueError("invalid_native_fps_contract")
        if len(self.hand_profiles) != 2 or len(self.effector_kinds) != 2:
            raise ValueError("left_right_profiles_required")
        for kind, profile in zip(self.effector_kinds, self.hand_profiles):
            if kind not in {"absent", "gripper", "faas_core32"} or not profile:
                raise ValueError("unknown_effector_profile")
        if not self.camera_mapping or len(self.camera_mapping) > 3:
            raise ValueError("one_to_three_verified_camera_views_required")
        if len(set(self.camera_mapping.values())) != len(self.camera_mapping):
            raise ValueError("duplicate_camera_destination")
        if not set(self.camera_mapping.values()) <= {f"observation.images.image{i}" for i in range(3)}:
            raise ValueError("invalid_camera_destination")

    def stats_scope(self):
        # Human-readable scope, deliberately not a hash. Calibration and FPS
        # changes cannot silently reuse stock32/absquat/other-source statistics.
        self.validate()
        return {
            "contract": self.contract, "source_id": self.source_id,
            "source_version": self.source_version, "source_family": self.source_family,
            "frame_mode": self.frame_mode, "frame_definition": self.frame_definition,
            "target_provenance": self.target_provenance,
            "raw_action_semantics": self.raw_action_semantics,
            "raw_rotation_convention": self.raw_rotation_convention,
            "gripper_convention": self.gripper_convention,
            "hand_profiles": list(self.hand_profiles), "effector_kinds": list(self.effector_kinds),
            "calibration_reference": self.calibration_reference,
            "effective_fps": self.effective_fps, "temporal_policy": self.temporal_policy,
            "horizon": 50, "action_reference": "all_targets_relative_to_observation_t",
        }


def checked_mask(x: Tensor, mask: Tensor) -> Tensor:
    if mask.dtype != torch.bool or mask.shape != x.shape:
        raise ValueError("mask_must_be_bool_and_exact_shape")
    if not torch.isfinite(x[mask]).all():
        raise ValueError("active_values_nonfinite")
    return torch.where(mask, x, torch.zeros_like(x))


def rot6d_to_matrix(x: Tensor) -> Tensor:
    if x.shape[-1] != 6 or not torch.isfinite(x).all():
        raise ValueError("invalid_rot6d")
    a, b = x[..., :3], x[..., 3:]
    na = a.norm(dim=-1, keepdim=True)
    if (na <= 1e-6).any():
        raise ValueError("degenerate_rot6d_first_column")
    a = a / na
    b = b - (a * b).sum(-1, keepdim=True) * a
    nb = b.norm(dim=-1, keepdim=True)
    if (nb <= 1e-6).any():
        raise ValueError("degenerate_rot6d_second_column")
    b = b / nb
    return torch.stack((a, b, torch.linalg.cross(a, b)), dim=-1)


def matrix_to_rot6d(x: Tensor) -> Tensor:
    return torch.cat((x[..., :, 0], x[..., :, 1]), dim=-1)


def prepare_horizon(state: Tensor, targets: Tensor, state_mask: Tensor,
                    target_mask: Tensor, action_is_pad: Tensor,
                    source: SourceContract) -> dict[str, Tensor]:
    """One unnormalized sample: state[96], absolute targets[50,82].

    A moving-camera source must already express ALL targets in the observation
    camera at t using reviewed extrinsics; frame labels alone cannot do this.
    """
    source.validate()
    if state.shape != (96,) or targets.shape != (50, 82):
        raise ValueError("requires_state96_target50x82")
    if action_is_pad.dtype != torch.bool or action_is_pad.shape != (50,):
        raise ValueError("requires_episode_padding_mask50")
    s = checked_mask(state, state_mask)
    checked_mask(targets, target_mask)
    mask = target_mask & ~action_is_pad[:, None]
    a = checked_mask(targets, mask).clone()
    if source.source_family == "human" and state_mask[82:].any():
        raise ValueError("human_arm_joint_state_must_be_inactive")
    identity = state.new_tensor([1., 0., 0., 0., 1., 0.])
    for side, kind in enumerate(source.effector_kinds):
        off = side * 41
        sm = state_mask[off:off+9]
        am = mask[:, off:off+9]
        if (sm.any() and not sm.all()) or (am.any(-1) != am.all(-1)).any():
            raise ValueError("partial_wrist_pose_mask")
        valid = am.all(-1)
        if valid.any() and not sm.all():
            raise ValueError("target_requires_current_wrist_reference")
        if kind == "absent":
            if state_mask[off:off+41].any() or mask[:, off:off+41].any():
                raise ValueError("absent_side_must_be_fully_masked")
        elif kind == "gripper":
            if state_mask[off+10:off+41].any() or mask[:, off+10:off+41].any():
                raise ValueError("gripper_only_uses_payload_slot0")
        # Validate active current rotations even when the entire horizon is pad.
        current = rot6d_to_matrix(s[off+3:off+9] if sm.all() else identity)
        if valid.any():
            future = rot6d_to_matrix(a[valid, off+3:off+9])
            a[valid, off:off+3] -= s[off:off+3]
            a[valid, off+3:off+9] = matrix_to_rot6d(future @ current.T)
    if not mask.any():
        raise ValueError("non_vqa_sample_has_no_active_action")
    return {"observation.state": s, "action": checked_mask(a, mask),
            "state_mask": state_mask, "action_mask": mask,
            "wrist_frame_mode_id": torch.tensor(FRAMES[source.frame_mode]),
            "egoverse_contract_id": torch.tensor(1)}


class MaskedMoments:
    """Streaming, mask-aware moments. Feed transformed H50 targets, not raw joints."""
    def __init__(self, width: int):
        self.count = torch.zeros(width, dtype=torch.float64)
        self.mean = torch.zeros(width, dtype=torch.float64)
        self.m2 = torch.zeros(width, dtype=torch.float64)

    def update(self, x: Tensor, mask: Tensor):
        x = checked_mask(x, mask).detach().cpu().double().reshape(-1, self.count.numel())
        m = mask.detach().cpu().reshape_as(x)
        n = m.sum(0).double()
        mean = x.sum(0) / n.clamp_min(1)
        m2 = torch.where(m, (x - mean).square(), 0).sum(0)
        total = self.count + n
        delta = mean - self.mean
        self.m2 += m2 + delta.square() * self.count * n / total.clamp_min(1)
        self.mean += delta * n / total.clamp_min(1)
        self.count = total

    def export(self):
        return {"count": self.count.tolist(), "mean": self.mean.tolist(),
                "std": torch.sqrt(self.m2 / self.count.clamp_min(1)).tolist()}


def normalize_masked(x: Tensor, mask: Tensor, stats: dict, *, source: SourceContract,
                     stats_scope: dict) -> Tensor:
    if stats_scope != source.stats_scope():
        raise ValueError("normalization_scope_mismatch")
    x = checked_mask(x, mask)
    count, mean, std = [torch.as_tensor(stats[k], device=x.device, dtype=x.dtype)
                        for k in ("count", "mean", "std")]
    if any(v.shape != (x.shape[-1],) or not torch.isfinite(v).all() for v in (count, mean, std)):
        raise ValueError("invalid_normalization_stats")
    if (count < 0).any() or (std < 0).any() or (mask & (count <= 0)).any():
        raise ValueError("active_dimension_missing_stats")
    return checked_mask((x - mean) / (std + 1e-8), mask)


def masked_action_mean(losses: Tensor, mask: Tensor, robot_samples: Tensor) -> Tensor:
    if losses.ndim != 3 or robot_samples.shape != (losses.shape[0],) or robot_samples.dtype != torch.bool:
        raise ValueError("invalid_loss_batch_shapes")
    checked_mask(losses, mask)
    if mask[~robot_samples].any():
        raise ValueError("vqa_only_sample_must_not_have_action_targets")
    counts = mask.sum((1, 2))
    if (counts[robot_samples] <= 0).any():
        raise ValueError("non_vqa_sample_has_no_active_action")
    selected = torch.where(mask, losses, 0).sum((1, 2)) / counts.clamp_min(1)
    return selected[robot_samples].mean() if robot_samples.any() else selected.sum() * 0


class FrameProjection(nn.Module):
    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base_projection = base
        self.frame_embedding = nn.Embedding(2, base.out_features, device=base.weight.device,
                                           dtype=base.weight.dtype)
        nn.init.zeros_(self.frame_embedding.weight)
        self.ids = None

    @property
    def weight(self):
        return self.base_projection.weight

    def forward(self, state):
        if self.ids is None or self.ids.shape != (state.shape[0],):
            raise ValueError("missing_frame_condition")
        return self.base_projection(state) + self.frame_embedding(self.ids.to(state.device))
