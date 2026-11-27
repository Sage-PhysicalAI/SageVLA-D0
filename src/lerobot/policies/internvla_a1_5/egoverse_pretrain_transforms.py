"""Admission gate for prepared EgoVerse views.

The gate intentionally does not manufacture EEF targets from joint positions
or infer camera/base frames. Such conversions belong in a reviewed offline
converter and must be represented in metadata before training.
"""
from dataclasses import dataclass
import torch
from lerobot.transforms.core import DataDict, DataTransformFn
from lerobot.utils.constants import ACTION, OBS_STATE
from .egoverse_pretrain_contract import SourceContract, FRAMES


@DataTransformFn.register_subclass("validate_egoverse_pretrain_view")
@dataclass
class ValidateEgoVersePretrainViewTransformFn(DataTransformFn):
    contract: dict | None = None

    def hydrate(self, dataset):
        raw = getattr(dataset.meta, "info", {}).get("egoverse")
        if raw is None:
            raise ValueError("missing_meta_info_egoverse_contract")
        return type(self)(contract=raw)

    def __call__(self, data: DataDict) -> DataDict:
        if self.contract is None:
            raise ValueError("unhydrated_egoverse_contract_gate")
        source = SourceContract.from_dict(self.contract)
        source.validate()
        state, action = data[OBS_STATE], data[ACTION]
        if state.shape[-1] != 96 or action.shape[-1] != 82 or action.shape[-2] != 50:
            raise ValueError("prepared_egoverse_view_requires_state96_action82_h50")
        state_mask = data.get("state_mask")
        action_mask = data.get("action_mask")
        if state_mask is None or action_mask is None:
            raise ValueError("prepared_egoverse_view_requires_masks")
        if state_mask.shape != state.shape or action_mask.shape != action.shape:
            raise ValueError("prepared_egoverse_mask_shape_mismatch")
        if state_mask.dtype != torch.bool or action_mask.dtype != torch.bool:
            raise ValueError("prepared_egoverse_masks_must_be_bool")
        if not torch.isfinite(state[state_mask]).all() or not torch.isfinite(action[action_mask]).all():
            raise ValueError("prepared_egoverse_active_values_nonfinite")
        pad = data.get(f"{ACTION}_is_pad")
        if pad is None or pad.shape[-1] != 50 or pad.dtype != torch.bool:
            raise ValueError("prepared_egoverse_requires_action_is_pad50")
        data["egoverse_contract_id"] = torch.tensor(1, dtype=torch.long)
        data["wrist_frame_mode_id"] = torch.tensor(FRAMES[source.frame_mode], dtype=torch.long)
        return data


@DataTransformFn.register_subclass("unify_egoverse_pretrain_inputs")
@dataclass
class UnifyEgoVersePretrainInputsTransformFn(DataTransformFn):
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
        for key in ("state_mask", "action_mask", "egoverse_contract_id", "wrist_frame_mode_id",
                    "action_is_pad"):
            if key in data:
                base[key] = data[key]
        return base


@DataTransformFn.register_subclass("unify_egoverse_pretrain_vqa_inputs")
@dataclass
class UnifyEgoVersePretrainVQAInputsTransformFn(UnifyEgoVersePretrainInputsTransformFn):
    def __call__(self, data: DataDict) -> DataDict:
        out = super().__call__(data)
        out["state_mask"] = torch.zeros_like(out["observation.state"], dtype=torch.bool)
        out["action_mask"] = torch.zeros_like(out["action"], dtype=torch.bool)
        out["egoverse_contract_id"] = torch.tensor(1, dtype=torch.long)
        out["wrist_frame_mode_id"] = torch.tensor(0, dtype=torch.long)
        out["action_is_pad"] = torch.ones(50, dtype=torch.bool)
        return out
