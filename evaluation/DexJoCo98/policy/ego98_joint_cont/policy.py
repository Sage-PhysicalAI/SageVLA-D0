"""Independent three-objective joint98 policy; frozen pretraining stays intact."""

from pathlib import Path

import torch
from ego98_joint.losses import action_mean, future_video_mean
from ego98_posttrain.inference_cache import independent_prefix_cache
from ego98_posttrain.posttrain_policy import DexJoCo98Policy, masked
from video_model import (
    StrictVideoInternVLAA15,
    require_precision,
    strict_video_constructor_scope,
)

from lerobot.policies.internvla_a1_5.configuration_internvla_a1_5 import (
    InternVLAA15Config,
)
from lerobot.policies.internvla_a1_5.modeling_internvla_a1_5 import InternVLAA15Policy
from lerobot.policies.pretrained import PreTrainedPolicy

from .contract import (
    PROJECTION_KEYS,
    install_cont_runtime,
    require_pretraining_shapes,
    require_cont_config,
)
from .objective import weighted_objective


class JointModel(StrictVideoInternVLAA15):
    def _video_objective(self, video_frames, learnable_out):
        device, dtype = require_precision(self.wan_video_model)
        projection = self.learnable_to_wan_proj
        context = projection(learnable_out.to(projection.weight)).to(
            device=device, dtype=dtype
        )
        video = video_frames.permute(0, 2, 1, 3, 4).to(
            device=device, dtype=torch.float32
        )
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            clean = self.wan_video_model.encode_video(video)
            condition = self.wan_video_model.encode_video(video[:, :, :1])
        clean, condition = clean.to(dtype), condition.to(dtype)
        ids = torch.randint(
            0, self.fm_video_scheduler.num_train_timesteps, (len(video),)
        )
        sigma = (
            self.fm_video_scheduler.sigmas[ids]
            .to(device=device, dtype=dtype)
            .view(-1, 1, 1, 1, 1)
        )
        timestep = self.fm_video_scheduler.timesteps[ids].to(device=device, dtype=dtype)
        noise = torch.randn_like(clean)
        noisy = clean * (1 - sigma) + noise * sigma
        noisy[:, :, :1] = condition
        with torch.amp.autocast("cuda", dtype=dtype):
            prediction = self.wan_dit_forward(noisy, context, timestep)
        return future_video_mean(prediction, noise - clean, self.frame_padding)

    def denoise_step(
        self,
        state,
        prefix_pad_masks,
        past_key_values,
        max_prefix_position_ids,
        x_t,
        timestep,
        fast_mask=None,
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
        return masked(velocity, self.evaluation_action_mask)


class JointPolicy(InternVLAA15Policy):
    def __init__(self, config):
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.config = config
        require_cont_config(config)
        with strict_video_constructor_scope():
            self.model = JointModel(config)
        vlm = self.model.qwen3_5_with_expert.qwen3_5
        for name in ("visual", "language_model"):
            if not hasattr(vlm, name):
                object.__setattr__(vlm, name, getattr(vlm.model, name))
        from lerobot.policies.internvla_a1_5.wan.modules.model import rope_params

        wan = self.model.wan_video_model.wan_model
        if wan.freqs.is_meta:
            width = wan.dim // wan.num_heads
            with torch.device("cpu"):
                value = torch.cat(
                    [
                        rope_params(1024, width - 4 * (width // 6)),
                        rope_params(1024, 2 * (width // 6)),
                        rope_params(1024, 2 * (width // 6)),
                    ],
                    dim=1,
                )
            if value.shape != wan.freqs.shape or value.dtype != wan.freqs.dtype:
                raise ValueError("teacher_rope_contract")
            wan.freqs = value.to(wan.patch_embedding.weight.device)
        self.model.to(config.device)
        if config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        self.reset()
        install_cont_runtime(self)

    def forward(self, batch):
        state = masked(batch["observation.state"], batch["state_mask"])
        action = masked(batch["action"], batch["action_mask"])
        noise = masked(
            self.model.sample_noise(action.shape, action.device), batch["action_mask"]
        )
        if bool((batch["action_mask"] & batch["action_is_pad"][:, :, None]).any()):
            raise ValueError("action_padding_must_be_masked")
        self.model.frame_padding = batch["video_frames_is_pad"]
        try:
            losses, ce, video, _, token_mask = self.model.forward(
                batch["observation.pixel_values"],
                batch["observation.image_grid_thw"],
                batch["observation.input_ids"],
                batch["observation.attention_mask"],
                state,
                action,
                labels=batch["VQA.labels"],
                fast_token_mask=batch["observation.fast_token_mask"],
                video_frames=batch["observation.video_frames"],
                video_mask=torch.ones(
                    len(state), dtype=torch.bool, device=state.device
                ),
                noise=noise,
            )
        finally:
            self.model.frame_padding = None
        fm = action_mean(losses, batch["action_mask"])
        total = weighted_objective(fm, video, ce)
        if not bool(torch.isfinite(total)):
            raise ValueError("nonfinite_joint_loss")
        return total, {
            "loss": float(total.detach()),
            "loss_action": float(fm.detach()),
            "loss_video": float(video.detach()),
            "loss_vqa": float(ce.mean().detach()),
            "supervised_tokens": int(token_mask.sum()),
            "video_valid_samples": int((~batch["video_frames_is_pad"].any(1)).sum()),
        }

    predict_action_chunk = DexJoCo98Policy.predict_action_chunk


def construct(qwen, wan, device):
    from lerobot.configs.types import FeatureType, PolicyFeature

    config = InternVLAA15Config(
        device=device,
        vlm_model_name_or_path=qwen,
        max_state_dim=98,
        max_action_dim=98,
        chunk_size=50,
        n_action_steps=50,
        tokenize_state=False,
        action_loss_only=False,
        enable_vqa_loss=True,
        lambda_vqa=1.0,
        video_loss_weight=1.0,
        knowledge_insulation=False,
        gradient_checkpointing=False,
        freeze_vision_encoder=False,
        train_expert_only=False,
        inference_backend="standard",
        dtype="bfloat16",
        video_precision="bfloat16",
        use_sdpa=True,
        action_expert_hidden_size=1024,
        action_expert_intermediate_size=3072,
        wan_checkpoint_path=wan,
        wan_config_path=wan,
        vae_path=str(Path(wan) / "Wan2.2_VAE.pth"),
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(98,))
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(98,))},
    )
    return JointPolicy(config)


def initialize(policy, checkpoint, expected_step):
    from lerobot.datasets.pretraining_layout import identifier
    """Weights-only posttraining initialization, never pretraining continuation."""
    payload = torch.load(checkpoint, mmap=True, map_location="cpu", weights_only=False)
    if (
        payload["step"] != expected_step
        or payload["versions"]["checkpoint"] != identifier("mixed-training-checkpoint")
    ):
        raise ValueError("bound_third_pretraining_checkpoint_required")
    if payload["recipe"].get("tokenize_state") is not True:
        raise ValueError("text_checkpoint_recipe_required")
    source, target = payload["model"], policy.state_dict()
    require_pretraining_shapes(
        {k: v.shape for k, v in source.items()}, {k: v.shape for k, v in target.items()}
    )
    with torch.no_grad():
        for key in source:
            value = target[key]
            if source[key].dtype != value.dtype:
                raise ValueError(f"student_dtype_mismatch:{key}")
            value.copy_(source[key])
            if not torch.equal(value.cpu(), source[key]):
                raise ValueError(f"student_copy_mismatch:{key}")
    # Initialize only the new adapter, independently of global constructor RNG.
    projection = policy.model.state_proj
    with torch.random.fork_rng(
        devices=[projection.weight.device.index] if projection.weight.is_cuda else []
    ):
        torch.manual_seed(42)
        projection.reset_parameters()
    if not all(
        p.requires_grad and bool(torch.isfinite(p).all())
        for p in projection.parameters()
    ):
        raise ValueError("new_projection_not_trainable_or_finite")
    return {
        "source_step": expected_step,
        "student_entries": len(target),
        "shared_student_equal": True,
        "source_student_entries": 951,
        "new_projection_keys": sorted(PROJECTION_KEYS),
        "projection_initialization": "torch_linear_reset_seed42_rng_fork",
        "continuous_state_projection_loaded": False,
        "tokenize_state": False,
        "optimizer_restored": False,
        "scheduler_restored": False,
    }
