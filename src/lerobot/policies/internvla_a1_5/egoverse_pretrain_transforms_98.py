"""98/98 route transforms (state98/action98, action_mode=abs, Rot6D v3).

Reads prepared parquet whose columns are already the canonical 98-wide
observation.state / action / state_mask / action_mask (absolute targets;
delta composition is NOT applied in abs mode). Frame-mode embedding is off;
frame/source metadata rides the text prompt.
"""
from dataclasses import dataclass
import torch
from lerobot.transforms.core import DataDict, DataTransformFn
from lerobot.utils.constants import ACTION, OBS_STATE
from .contract98 import CONTRACT, FRAMES


@DataTransformFn.register_subclass("validate_egoverse_pretrain98_view")
@dataclass
class ValidateEgoVersePretrain98ViewTransformFn(DataTransformFn):
    contract: dict | None = None

    def hydrate(self, dataset):
        raw = getattr(dataset.meta, "info", {}).get("ego98")
        if raw is None:
            raise ValueError("missing_meta_info_ego98_contract")
        return type(self)(contract=raw)

    def __call__(self, data: DataDict) -> DataDict:
        if self.contract is None:
            raise ValueError("unhydrated_ego98_contract_gate")
        # The stock chain composes schema-level state/action; the 98-wide
        # prepared tensors ride dedicated keys and REPLACE them here.
        if "ego.state98" in data:
            data[OBS_STATE] = data.pop("ego.state98")
            data[ACTION] = data.pop("ego.action98")
            sm = data.pop("ego.state_mask")
            # the observed frame's mask: drop any delta-window leading dim
            data["state_mask"] = sm[0] if sm.dim() == 2 else sm
            data["action_mask"] = data.pop("ego.action_mask")
            for k in ("action_is_pad", f"{ACTION}_is_pad"):
                if k not in data and "ego.action_is_pad" in data:
                    data[k] = data.pop("ego.action_is_pad")
        if self.contract.get("contract") != CONTRACT:
            raise ValueError("foreign_ego98_contract")
        if self.contract.get("action_mode") != "abs":
            raise ValueError("ego98_smoke_requires_abs_action_mode")
        # the stock schema mapping recomposes native state/action columns;
        # the 98-wide canonical values ride obs98/act98 and override them here
        if "obs98" not in data or "act98" not in data:
            raise ValueError("prepared_ego98_requires_obs98_act98_columns")
        data[OBS_STATE], data[ACTION] = data["obs98"], data["act98"]
        state, action = data[OBS_STATE], data[ACTION]
        if state.dim() == 2 and state.shape[0] == 1:
            data[OBS_STATE] = state = state[0]
            if "state_mask" in data and data["state_mask"].dim() == 2:
                data["state_mask"] = data["state_mask"][0]
        if state.shape[-1] != 98 or action.shape[-2:] != (50, 98):
            raise ValueError(f"prepared_ego98_requires_state98_action98_h50:{tuple(state.shape)},{tuple(action.shape)}")
        state_mask = data.get("state_mask")
        action_mask = data.get("action_mask")
        if state_mask is None or action_mask is None:
            raise ValueError("prepared_ego98_requires_masks")
        if state_mask.shape != state.shape or action_mask.shape != action.shape:
            raise ValueError("ego98_mask_shape_mismatch")
        if state_mask.dtype != torch.bool or action_mask.dtype != torch.bool:
            raise ValueError("ego98_masks_must_be_bool")
        if not torch.isfinite(state[state_mask]).all() or not torch.isfinite(action[action_mask]).all():
            raise ValueError("ego98_active_values_nonfinite")
        pad = data.get(f"{ACTION}_is_pad")
        if pad is None:
            # ego.*-keyed horizons carry no loader-generated pad flag; the
            # delta machinery only yields complete in-episode windows
            pad = data[f"{ACTION}_is_pad"] = torch.zeros(50, dtype=torch.bool)
        if pad.shape[-1] != 50 or pad.dtype != torch.bool:
            raise ValueError("ego98_requires_action_is_pad50")
        data["egoverse_contract_id"] = torch.tensor(1, dtype=torch.long)
        data["wrist_frame_mode_id"] = torch.tensor(
            FRAMES[self.contract.get("eef_frame", "robot_base_delta")], dtype=torch.long)
        return data


@DataTransformFn.register_subclass("unify_egoverse_pretrain98_inputs")
@dataclass
class UnifyEgoVersePretrain98InputsTransformFn(DataTransformFn):
    num_video_frames: int = 4
    video_height: int = 224
    video_width: int = 224

    def __call__(self, data: DataDict) -> DataDict:
        from lerobot.utils.constants import OBS_STR
        base = {
            "observation.state": data["observation.state"],
            "action": data["action"],
            f"{OBS_STR}.pixel_values": data[f"{OBS_STR}.pixel_values"],
            f"{OBS_STR}.image_grid_thw": data[f"{OBS_STR}.image_grid_thw"],
            f"{OBS_STR}.input_ids": data[f"{OBS_STR}.input_ids"],
            f"{OBS_STR}.attention_mask": data[f"{OBS_STR}.attention_mask"],
            f"{OBS_STR}.fast_token_mask": data.get(f"{OBS_STR}.fast_token_mask",
                torch.zeros_like(data[f"{OBS_STR}.input_ids"], dtype=torch.bool)),
            "VQA.labels": data["VQA.labels"], "vqa_type": data["vqa_type"],
            "label_mode": data.get("label_mode", torch.tensor(0, dtype=torch.long)),
            "observation.video_frames": data.get("observation.video_frames", torch.zeros(
                self.num_video_frames + 1, 3, self.video_height, self.video_width)),
        }
        for key in ("state_mask", "action_mask", "egoverse_contract_id",
                    "wrist_frame_mode_id", "action_is_pad"):
            if key in data:
                base[key] = data[key]
        return base


@DataTransformFn.register_subclass("unify_egoverse_pretrain98_vqa_inputs")
@dataclass
class UnifyEgoVersePretrain98VQAInputsTransformFn(UnifyEgoVersePretrain98InputsTransformFn):
    def __call__(self, data: DataDict) -> DataDict:
        out = super().__call__(data)
        out["state_mask"] = torch.zeros_like(out["observation.state"], dtype=torch.bool)
        out["action_mask"] = torch.zeros_like(out["action"], dtype=torch.bool)
        out["egoverse_contract_id"] = torch.tensor(1, dtype=torch.long)
        out["wrist_frame_mode_id"] = torch.tensor(0, dtype=torch.long)
        out["action_is_pad"] = torch.ones(50, dtype=torch.bool)
        return out
