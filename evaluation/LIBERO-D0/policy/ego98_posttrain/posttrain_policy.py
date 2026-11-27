"""98D action-only DexJoCo policy using the selected PT model implementation."""

from contextlib import nullcontext

import torch

from lerobot.policies.internvla_a1_5.modeling_internvla_a1_5 import (
    InternVLAA15,
    InternVLAA15Policy,
)
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import OBS_STR

from .inference_cache import independent_prefix_cache


def masked(value, mask):
    if value.shape != mask.shape or mask.dtype != torch.bool:
        raise ValueError("mask_shape_or_type_mismatch")
    if not bool(torch.isfinite(value).all()):
        raise ValueError("nonfinite_policy_values")
    return torch.where(mask, value, torch.zeros_like(value))


class MaskedActionModel(InternVLAA15):
    def denoise_step(
        self, state, prefix_pad_masks, past_key_values, max_prefix_position_ids, x_t, timestep, fast_mask=None
    ):
        velocity = super().denoise_step(
            state,
            prefix_pad_masks,
            independent_prefix_cache(past_key_values),
            max_prefix_position_ids,
            x_t,
            timestep,
            fast_mask=fast_mask,
        )
        mask = getattr(self, "evaluation_action_mask", None)
        if mask is None:
            raise ValueError("missing_evaluation_action_mask")
        return masked(velocity, mask)


class DexJoCo98Policy(InternVLAA15Policy):
    """Both initialization routes share continuous-state98, H50 and masked FM."""

    def __init__(self, config):
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        if (config.max_state_dim, config.max_action_dim, config.chunk_size) != (
            98,
            98,
            50,
        ):
            raise ValueError("expected_state98_action98_h50")
        if config.tokenize_state or not config.action_loss_only or config.enable_vqa_loss:
            raise ValueError("expected_continuous_state_and_action_only_posttrain")
        if config.inference_backend != "standard":
            raise ValueError("posttrain98_requires_standard_backend")
        self.config = config
        self.model = MaskedActionModel(config)
        vlm = self.model.qwen3_5_with_expert.qwen3_5
        for name in ("visual", "language_model"):
            if not hasattr(vlm, name):
                object.__setattr__(vlm, name, getattr(vlm.model, name))
        self.to(config.device)
        self.reset()

    def forward(self, batch):
        state = masked(batch["observation.state"], batch["state_mask"])
        actions = masked(batch["action"], batch["action_mask"])
        if actions.shape != (state.shape[0], 50, 98) or state.shape[1:] != (98,):
            raise ValueError("posttrain98_batch_shape")
        noise = masked(self.model.sample_noise(actions.shape, actions.device), batch["action_mask"])
        prefix = OBS_STR + "."
        losses, _, _, _, _ = self.model.forward(
            batch[prefix + "pixel_values"],
            batch[prefix + "image_grid_thw"],
            batch[prefix + "input_ids"],
            batch[prefix + "attention_mask"],
            state,
            actions,
            noise=noise,
            labels=None,
            fast_token_mask=batch.get(prefix + "fast_token_mask"),
        )
        counts = batch["action_mask"].sum(dim=(-1, -2))
        if not bool((counts > 0).all()):
            raise ValueError("zero_supervision_sample")
        mean = (masked(losses, batch["action_mask"]).sum(dim=(-1, -2)) / counts).mean()
        total = 10 * mean
        if not bool(torch.isfinite(total)):
            raise ValueError("nonfinite_posttrain_loss")
        return total, {
            "loss": total.detach().item(),
            "loss_action": mean.detach().item(),
        }

    @torch.no_grad()
    def predict_action_chunk(self, batch):
        self.eval()
        state = masked(batch["observation.state"], batch["state_mask"])
        mask = batch["action_mask"]
        if mask.shape != (state.shape[0], 50, 98) or mask.dtype != torch.bool:
            raise ValueError("evaluation_action_mask_shape")
        prefix = OBS_STR + "."
        noise = masked(self.model.sample_noise(mask.shape, state.device), mask)
        self.model.evaluation_action_mask = mask
        try:
            # Training forward already establishes this boundary. The stock
            # standalone sampler does not: FP32 continuous-state/action paths
            # otherwise reach BF16 expert linear layers during cached inference.
            context = torch.autocast("cuda", dtype=torch.bfloat16) if state.is_cuda else nullcontext()
            with context:
                actions = self.model.sample_actions(
                    batch[prefix + "pixel_values"],
                    batch[prefix + "image_grid_thw"],
                    batch[prefix + "input_ids"],
                    batch[prefix + "attention_mask"],
                    state,
                    fast_token_mask=batch.get(prefix + "fast_token_mask"),
                    noise=noise,
                )
        finally:
            self.model.evaluation_action_mask = None
        return masked(actions, mask)
