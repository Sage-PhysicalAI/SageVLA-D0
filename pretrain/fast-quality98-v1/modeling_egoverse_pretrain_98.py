"""Joint VLM/flow/video forward for already-reviewed Ego pretraining batches.

This is NOT a raw stock32 dataset adapter. A prepared mixed-data pipeline must
attach the contract marker/masks after source-contract validation. Existing
stock/DexJoCo entrypoints are deliberately unchanged.
"""
import torch
from .configuration_egoverse_pretrain_98 import EgoPretrain98Config
from .egoverse_pretrain_contract import FrameProjection, checked_mask, masked_action_mean
from .modeling_internvla_a1_5 import InternVLAA15Policy
from fast_quality98 import validate_quality_tokens98


def validate_prepared_98_batch(batch):
    """Reject foreign/unreviewed input; never manufacture frames or metadata."""
    required = ('observation.state', 'action', 'state_mask', 'action_mask',
                'egoverse_contract_id', 'wrist_frame_mode_id', 'vqa_type')
    missing = [key for key in required if key not in batch]
    if missing:
        raise ValueError(f'missing_prepared_98_fields:{missing}')
    state, actions = batch['observation.state'], batch['action']
    if actions.ndim != 3:
        raise ValueError('requires_real_action_horizon_Bx50x98')
    b = actions.shape[0]
    if b < 1 or actions.shape != (b, 50, 98) or state.shape != (b, 98):
        raise ValueError('requires_prepared_state_Bx98_action_Bx50x98')
    marker, ids, vqa = [batch[k] for k in ('egoverse_contract_id', 'wrist_frame_mode_id', 'vqa_type')]
    if marker.dtype != torch.long or marker.shape != (b,) or not (marker == 1).all():
        raise ValueError('unreviewed_or_foreign_batch_contract')
    if ids.dtype != torch.long or ids.shape != (b,) or not ((ids == 0) | (ids == 1)).all():
        raise ValueError('invalid_frame_ids')
    if vqa.dtype != torch.long or vqa.shape != (b,) or not ((vqa == 0) | (vqa == 1) | (vqa == 2)).all():
        raise ValueError('invalid_vqa_type')
    checked_mask(state, batch['state_mask'])
    checked_mask(actions, batch['action_mask'])
    return state, actions, marker, ids, vqa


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
        state, actions, marker, ids, vqa = validate_prepared_98_batch(batch)
        validate_quality_tokens98(batch)
        if self.config.knowledge_insulation:
            raise ValueError("QC fallback recipe requires action-to-VLM gradient path")
        b = actions.shape[0]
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
                       "action_active_fraction": am.float().mean().item(),
                       "hand_qc_degraded_fraction": batch["hand_qc_degraded"].float().mean().item(),
                       "fast_supervised_sample_fraction": fast.any(dim=1).float().mean().item()}
