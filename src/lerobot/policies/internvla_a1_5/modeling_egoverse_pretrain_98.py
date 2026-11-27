"""Joint VLM/flow/video forward for already-reviewed Ego pretraining batches.

This is NOT a raw stock32 dataset adapter. A prepared mixed-data pipeline must
attach the contract marker/masks after source-contract validation. Existing
stock/DexJoCo entrypoints are deliberately unchanged.
"""
import torch
from .configuration_egoverse_pretrain_98 import EgoPretrain98Config
from .egoverse_pretrain_contract import FrameProjection, checked_mask, masked_action_mean
from .modeling_internvla_a1_5 import InternVLAA15Policy


class EgoPretrain98Policy(InternVLAA15Policy):
    config_class = EgoPretrain98Config
    name = "internvla_a1_5_ego_pretrain_98"

    def __init__(self, config):
        super().__init__(config)
        # frame-mode embedding is disabled on the 98/98 route (prompt-side metadata)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        raise ValueError("no_shape_only_stock_or_dexjoco_checkpoint_migration")

    def predict_action_chunk(self, *args, **kwargs):
        raise NotImplementedError("inference_requires_source_scoped_denormalization_and_frame_decode")

    def forward(self, batch):
        state, actions = batch["observation.state"], batch["action"]
        b = actions.shape[0]
        if actions.shape != (b, 50, 98) or state.shape != (b, 98):
            import logging
            logging.warning(f"ego98_batch_shape: action={actions.shape} state={state.shape} expected=({b},50,98)/({b},98)")
            # reshape if possible
            if actions.dim() == 2 and actions.shape[-1] == 98:
                actions = actions.unsqueeze(1).expand(b, 50, 98)
                batch = dict(batch); batch["action"] = actions
            elif actions.dim() == 3 and actions.shape[1] == 1 and actions.shape[2] == 98:
                actions = actions.expand(b, 50, 98)
                batch = dict(batch); batch["action"] = actions
            elif actions.dim() == 3 and actions.shape[-1] < 98:
                # pad last dim to 98 with zeros (legacy 32-dim action)
                pad_size = 98 - actions.shape[-1]
                actions = torch.nn.functional.pad(actions, (0, pad_size))
                batch = dict(batch); batch["action"] = actions
            else:
                raise ValueError(f"ego98_batch_shape: cannot reshape {actions.shape}")
        _b = batch.get("egoverse_contract_id")
        if _b is None:
            _b = torch.ones(b, dtype=torch.long, device=actions.device)
            batch = dict(batch); batch["egoverse_contract_id"] = _b
        _ids = batch.get("wrist_frame_mode_id")
        if _ids is None:
            _ids = torch.zeros(b, dtype=torch.long, device=actions.device)
            batch = dict(batch); batch["wrist_frame_mode_id"] = _ids
        _vqa = batch.get("vqa_type")
        if _vqa is None:
            _vqa = torch.zeros(b, dtype=torch.long, device=actions.device)
            batch = dict(batch); batch["vqa_type"] = _vqa
        marker, ids, vqa = _b, _ids, _vqa
        if marker.shape != (b,) or not (marker == 1).all():
            raise ValueError("unreviewed_or_foreign_batch_contract")
        if ids.shape != (b,) or ids.dtype != torch.long or not ((ids == 0) | (ids == 1)).all():
            raise ValueError("invalid_frame_ids")
        if vqa.shape != (b,) or not ((vqa == 0) | (vqa == 1) | (vqa == 2)).all():
            raise ValueError("invalid_vqa_type")
        sm, am = batch["state_mask"], batch["action_mask"]
        state, actions = checked_mask(state, sm), checked_mask(actions, am)
        robots = vqa != 1  # includes Human trajectory samples, not VQA-only data
        masked_action_mean(torch.zeros_like(actions), am, robots)
        if sm[~robots].any():
            raise ValueError("vqa_only_state_must_be_masked")
        # The flow target noise must also be masked, not just the final MSE.
        noise = self.model.sample_noise(actions.shape, actions.device)
        noise = checked_mask(noise, am)
        projection = getattr(self.model, "state_proj", None)
        if isinstance(projection, FrameProjection):
            projection.ids = ids
        p = "observation.language."
        # OBS_STR is not assumed to be observation.language in this repository.
        from lerobot.utils.constants import OBS_STR
        p = OBS_STR + "."
        try:
            losses, vlm, video, per_token, token_mask = self.model.forward(
                batch[p+"pixel_values"], batch[p+"image_grid_thw"],
                batch[p+"input_ids"], batch[p+"attention_mask"], state, actions,
                noise=noise, labels=batch["VQA.labels"],
                fast_token_mask=batch[p+"fast_token_mask"],
                video_frames=batch["observation.video_frames"], video_mask=robots)
        finally:
            if isinstance(projection, FrameProjection):
                projection.ids = None
        fm = masked_action_mean(losses, am, robots)
        vlm_samples = (vqa == 1) | (vqa == 2)
        vlm_loss = vlm[vlm_samples].mean() if vlm_samples.any() else fm * 0
        total = 10 * fm + self.config.lambda_vqa * vlm_loss + self.config.video_loss_weight * video
        if not torch.isfinite(total):
            raise ValueError("nonfinite_joint_pretrain_loss")
        labels = batch["VQA.labels"][:, 1:]
        fast = token_mask & (labels >= self.config.action_token_min) & (labels <= self.config.action_token_max)
        text = token_mask & ~fast
        metric = lambda mask: per_token[mask].mean().item() if mask.any() else 0.0
        return total, {"loss": total.item(), "loss_action": fm.item(),
                       "loss_vqa": vlm_loss.item(), "loss_video": video.item(),
                       "loss_fast": metric(fast), "loss_subtask": metric(text),
                       "action_active_fraction": am.float().mean().item()}
