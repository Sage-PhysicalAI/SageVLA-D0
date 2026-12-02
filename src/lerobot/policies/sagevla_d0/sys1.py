"""SageVLA D0 Sys1 reuses the A1.5 student with the 98-slot action contract."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from lerobot.policies.internvla_a1_5.action_tokens import ACTION_TOKEN_MAX, ACTION_TOKEN_MIN
from lerobot.policies.internvla_a1_5.configuration_internvla_a1_5 import InternVLAA15Config
from lerobot.policies.internvla_a1_5.egoverse_pretrain_contract import masked_action_mean
from lerobot.policies.internvla_a1_5.modeling_internvla_a1_5 import (
    InternVLAA15Policy,
    make_att_2d_masks,
)

from .attention import LayerKV, TextContext, attend, finish_full, linear_layer, project_kv, project_qkv
from .checkpoint import FORMAT, branch_state, read_payload
from .hand_layout import HAND_LAYOUTS, HandLayout, validate_layout


@dataclass
class Sys1Inputs:
    pixels: Tensor
    grids: Tensor
    tokens: Tensor
    valid: Tensor
    state: Tensor
    action_mask: Tensor


class SageVLAD0Sys1(InternVLAA15Policy):
    """Action-only student with its original checkpoint parameter names."""

    name = "sagevla_d0_sys1"

    def __init__(self, qwen: str, device: str):
        super().__init__(
            InternVLAA15Config(
                device=device,
                vlm_model_name_or_path=qwen,
                max_state_dim=98,
                max_action_dim=98,
                tokenize_state=True,
                action_loss_only=True,
                enable_vqa_loss=False,
                freeze_learnable_tokens=True,
                video_loss_weight=0.0,
            )
        )
        model = self.model
        vlm = model.qwen3_5_with_expert.qwen3_5
        for name in ("visual", "language_model"):
            if not hasattr(vlm, name):
                object.__setattr__(vlm, name, getattr(vlm.model, name))
        # The 98-slot student serialized this projection even for action-only training.
        model.learnable_to_wan_proj = nn.Linear(1024, 3072, device=device).requires_grad_(False)
        model.register_buffer(
            "_wan_grid_sizes",
            torch.tensor(
                [
                    1 + self.config.num_video_frames // 4,
                    self.config.video_height // 32,
                    self.config.video_width // 32,
                ],
                device=device,
            ),
        )
        model.learnable_tokens.requires_grad_(False)
        model.learnable_tokens_in_proj.requires_grad_(False)
        for module in model.modules():
            if hasattr(module, "causal_conv1d_fn"):
                module.causal_conv1d_fn = None
        language = self.text_model
        last = language.layers[-1]
        if last.layer_type != "full_attention":
            raise ValueError("The final VLM layer must be full attention")
        last.self_attn.o_proj.requires_grad_(False)
        last.mlp.requires_grad_(False)
        last.post_attention_layernorm.requires_grad_(False)
        language.norm.requires_grad_(False)
        model.qwen3_5_with_expert.qwen3_5.lm_head.requires_grad_(False)
        language.embed_tokens.requires_grad_(True)

    @property
    def text_model(self):
        return self.model.qwen3_5_with_expert.qwen3_5.language_model

    @torch.no_grad()
    def load_student(self, path: Path, *, layout: HandLayout | None = None) -> int:
        payload = read_payload(path)
        saved = payload["model"]
        posttrained = payload.get("format") == FORMAT
        if layout is not None:
            if not posttrained or payload["identity"]["stage"] != "sys1":
                raise ValueError("Frozen Sys0 training requires a checkpoint from the Sys1 stage")
            recorded = HAND_LAYOUTS["revo2"].identity() | payload["identity"]["data"]
            validate_layout(
                recorded, hand=layout.name, arm_slots=layout.arm_slots, hand_slots=layout.hand_slots
            )
        if posttrained:
            saved = branch_state(saved, "sys1")
        self.restore_student(saved)
        return payload["step"]

    @torch.no_grad()
    def restore_student(self, saved: dict[str, Tensor]) -> None:
        current = self.state_dict()
        if current.keys() != saved.keys():
            missing, extra = sorted(current.keys() - saved.keys()), sorted(saved.keys() - current.keys())
            raise ValueError(f"Sys1 checkpoint keys differ. Missing {missing}. Unexpected {extra}.")
        for key, tensor in current.items():
            if tensor.shape != saved[key].shape or tensor.dtype != saved[key].dtype:
                raise ValueError(
                    f"Sys1 shape or dtype differs for {key}: {tuple(saved[key].shape)} {saved[key].dtype}"
                )
        head = "model.qwen3_5_with_expert.qwen3_5.lm_head.weight"
        embedding = "model.qwen3_5_with_expert.qwen3_5.model.language_model.embed_tokens.weight"
        if not torch.equal(saved[head], saved[embedding]):
            raise ValueError("Sys1 embedding and LM-head aliases disagree")
        self.load_state_dict(saved, strict=True)

    def action_loss(self, inputs: Sys1Inputs, actions: Tensor) -> Tensor:
        model = self.model
        noise = model.sample_noise(actions.shape, actions.device).masked_fill(~inputs.action_mask, 0)
        mse, *_ = model(
            inputs.pixels,
            inputs.grids,
            inputs.tokens,
            inputs.valid,
            inputs.state,
            actions,
            noise=noise,
        )
        # Equal per-sample weighting, including when the sampler pads eligible targets.
        return 10 * masked_action_mean(
            mse, inputs.action_mask, torch.ones(len(actions), device=actions.device, dtype=torch.bool)
        )

    def rollout(self, inputs: Sys1Inputs, noise: Tensor | None = None) -> tuple[Tensor, TextContext]:
        """Keep the prefix and final vector-field gradients for Full training."""
        tensors = self.prepare_rollout(inputs, noise)
        return self.sample_rollout(*tensors)

    def prepare_rollout(
        self, inputs: Sys1Inputs, noise: Tensor | None = None, *, prefix_data=None
    ) -> tuple[Tensor, ...]:
        model = self.model
        if ((inputs.tokens >= ACTION_TOKEN_MIN) & (inputs.tokens <= ACTION_TOKEN_MAX)).any():
            raise ValueError("Sys1 condition must use observation tokens without action targets")
        if prefix_data is None:
            prefix, valid, boundaries = model.embed_prefix(
                inputs.pixels, inputs.grids, inputs.tokens, inputs.valid
            )
            prefix_positions, _ = model.get_position_ids(inputs.tokens, inputs.grids, valid)
        else:
            prefix, valid, boundaries, prefix_positions = prefix_data
        noise = torch.randn_like(inputs.action_mask, dtype=torch.float32) if noise is None else noise
        start = model.config.num_learnable_tokens
        suffix_slots = torch.arange(start + model.config.chunk_size, device=inputs.state.device)
        suffix_boundaries = (suffix_slots == 0) | (suffix_slots == start)
        return (
            prefix,
            valid.bool(),
            boundaries,
            prefix_positions,
            inputs.state,
            inputs.action_mask,
            noise,
            suffix_boundaries,
        )

    def sample_rollout(
        self, prefix, valid, boundaries, prefix_positions, state, action_mask, noise, suffix_boundaries
    ):
        model = self.model
        expert = model.qwen3_5_with_expert.action_expert
        text = self.text_model
        allowed = make_att_2d_masks(valid, boundaries)
        layers = {}
        prefix_table = text.rotary_emb(prefix, prefix_positions)

        def prefix_rotary(*_):
            return prefix_table

        for i, layer in enumerate(text.layers):
            if layer.layer_type == "linear_attention":
                prefix = linear_layer(layer, prefix, valid)
                continue
            if i == len(text.layers) - 1:
                layers[i] = project_kv(layer, prefix, prefix_rotary, prefix_positions)
                continue
            q, k, v, gate = project_qkv(layer, prefix, prefix_rotary, prefix_positions)
            layers[i] = LayerKV(k, v)
            prefix = finish_full(layer, prefix, attend(layer, q, k, v, allowed), gate)

        generated = noise.masked_fill(~action_mask, 0)
        max_position = prefix_positions.amax(-1, keepdim=True)
        steps = model.config.num_inference_steps
        suffix_table = None

        def suffix_rotary(*_):
            return suffix_table

        for step in range(steps):
            final = step == steps - 1
            if final and torch.is_grad_enabled():
                torch.clear_autocast_cache()
            with torch.set_grad_enabled(torch.is_grad_enabled() and final):
                tau = state.new_full((len(generated),), 1 - step / steps)
                hidden, suffix_valid, suffix_ar = model.embed_suffix(
                    state, generated.detach().to(state.dtype), tau, suffix_boundaries=suffix_boundaries
                )
                if suffix_table is None:
                    length = hidden.shape[1]
                    positions = max_position + torch.arange(1, length + 1, device=hidden.device)[None, None]
                    suffix_table = text.rotary_emb(hidden, positions)
                    allowed = torch.cat(
                        (
                            valid[:, None, :].expand(-1, length, -1),
                            make_att_2d_masks(suffix_valid, suffix_ar),
                        ),
                        -1,
                    )
                for i, layer in enumerate(expert.layers):
                    if layer.layer_type == "linear_attention":
                        hidden = linear_layer(layer, hidden, suffix_valid)
                        continue
                    q, k, v, gate = project_qkv(layer, hidden, suffix_rotary, positions)
                    layer_kv = layers[i]
                    out = attend(
                        layer, q, torch.cat((layer_kv.key, k), 2), torch.cat((layer_kv.value, v), 2), allowed
                    )
                    hidden = finish_full(layer, hidden, out, gate)
                velocity = model.action_out_proj(expert.norm(hidden)[:, -model.config.chunk_size :].float())
                generated = (generated - velocity / steps).masked_fill(~action_mask, 0)

        # Zero padded K/V as in the sealed SageVLA D0 boundary.
        padding = ~valid[:, None, :, None]
        context = TextContext(
            {
                i: LayerKV(kv.key.masked_fill(padding, 0), kv.value.masked_fill(padding, 0))
                for i, kv in layers.items()
            },
            valid,
            prefix_positions,
        )
        return generated, context
