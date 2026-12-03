"""SageVLA D0 with a metadata token and separate trajectory and wrench memory."""

from copy import deepcopy

import torch
import torch.nn.functional as functional
from torch import Tensor, nn
from transformers.models.qwen3_5 import Qwen3_5TextModel, modeling_qwen3_5 as qwen

from .attention import LayerKV, TextContext, joint_attention_plan, run_joint_expert, suffix_positions
from .pose import compose, relative, require


def _time_features(times: Tensor, frequencies: Tensor) -> Tensor:
    angles = times[..., None] * frequencies * 2 * torch.pi
    return torch.cat((times[..., None], angles.sin(), angles.cos()), -1)


class ContextMemory(nn.Module):
    """Project a sequence into the full-attention layers of the action expert."""

    def __init__(self, text_config, channels: int, *, trajectory: bool = False, low=None, span=None):
        super().__init__()
        width = 256
        self.layer_indices = tuple(
            i for i, kind in enumerate(text_config.layer_types) if kind == "full_attention"
        )
        self.kv_heads, self.head_dim = text_config.num_key_value_heads, text_config.head_dim
        encoder = nn.Sequential(nn.Linear(channels, width), nn.SiLU(), nn.Linear(width, width))
        frequencies = torch.tensor([1, 2, 4, 8], dtype=torch.float32)
        if trajectory:
            self.pose_encoder = encoder
            self.register_buffer("low", low.float())
            self.register_buffer("span", span.float())
            self.register_buffer("frequencies", frequencies)
        else:
            self.force_encoder = encoder
            self.register_buffer("time_features", _time_features(torch.arange(-49, 1) / 120, frequencies))
        self.time_encoder = nn.Linear(9, width)
        kv_width = self.kv_heads * self.head_dim
        self.key_heads = nn.ModuleList(nn.Linear(width, kv_width) for _ in self.layer_indices)
        self.value_heads = nn.ModuleList(nn.Linear(width, kv_width) for _ in self.layer_indices)

    def forward(
        self,
        values: Tensor,
        context: TextContext,
        rotary: nn.Module,
        times: Tensor | None = None,
        *,
        check=require,
    ):
        check(torch.isfinite(values).all(), "SageVLA D0 context contains nonfinite values")
        if times is None:
            memory = self.force_encoder(values) + self.time_encoder(self.time_features)[None]
        else:
            normalized = 2 * (values.float() - self.low) / self.span - 1
            features = _time_features(times.detach().float(), self.frequencies)
            memory = self.pose_encoder(normalized) + self.time_encoder(features)
        batch, length = memory.shape[:2]
        positions = suffix_positions(context, length)
        cos, sin = rotary(memory, positions)
        shape = (batch, length, self.kv_heads, self.head_dim)
        layers = {}
        for slot, index in enumerate(self.layer_indices):
            key = self.key_heads[slot](memory).view(shape).transpose(1, 2)
            value = self.value_heads[slot](memory).view(shape).transpose(1, 2)
            _, key = qwen.apply_rotary_pos_emb(torch.zeros_like(key), key, cos, sin)
            prefix = context.layers[index]
            layers[index] = LayerKV(torch.cat((prefix.key, key), 2), torch.cat((prefix.value, value), 2))
        valid = torch.ones(batch, length, dtype=torch.bool, device=memory.device)
        return TextContext(
            layers,
            torch.cat((context.mask, valid), -1),
            torch.cat((context.positions, positions), -1),
        )


class SageVLAD0Sys0(nn.Module):
    """Qwen action expert with pose7+wrench6 flow and an eight-feature prefix."""

    def __init__(self, text_config):
        super().__init__()
        expert_config = deepcopy(text_config)
        expert_config.hidden_size = 1024
        expert_config.intermediate_size = 3072
        expert_config.vocab_size = 1
        self.expert = Qwen3_5TextModel(expert_config)
        self.expert.embed_tokens = None
        for layer in self.expert.layers:
            if layer.layer_type == "linear_attention":
                layer.linear_attn.causal_conv1d_fn = None
        width = expert_config.hidden_size
        self.metadata_in = nn.Linear(8, width)
        self.metadata_out = nn.Linear(width, width)
        self.state_in = nn.Linear(13, width)
        self.time_in = nn.Linear(2 * width, width)
        self.time_out = nn.Linear(width, width)
        self.state_out = nn.Linear(width, 13)

    def _trajectory_tokens(self, value, tau):
        width = self.state_in.out_features
        fraction = torch.linspace(0, 1, width // 2, device=tau.device, dtype=torch.float64)
        periods = 0.004 * (4.0 / 0.004) ** fraction
        angles = 2 * torch.pi * tau[:, None].double() / periods
        time = torch.cat((angles.sin(), angles.cos()), -1).to(value.dtype)
        state = self.state_in(value)
        joined = torch.cat((state, time[:, None].expand(-1, value.shape[1], -1)), -1)
        return self.time_out(functional.silu(self.time_in(joined)))

    def _metadata_token(self, metadata):
        return self.metadata_out(functional.silu(self.metadata_in(metadata)))[:, None]

    def velocity(self, value: Tensor, tau: Tensor, context: TextContext, metadata: Tensor) -> Tensor:
        trajectory = self._trajectory_tokens(value, tau)
        hidden = torch.cat((self._metadata_token(metadata), trajectory), 1)
        return self.state_out(run_joint_expert(self.expert, hidden, context)[:, 1:])

    def _sampling_velocity(self, context, metadata, check):
        token = self._metadata_token(metadata)
        plan = None

        def predict(value, tau, _context, _metadata):
            nonlocal plan
            hidden = torch.cat((token, self._trajectory_tokens(value, tau)), 1)
            if plan is None:
                plan = joint_attention_plan(self.expert, hidden, context, check=check, reuse_rotary=True)
            return self.state_out(run_joint_expert(self.expert, hidden, context, plan=plan)[:, 1:])

        return predict

    def flow_losses(self, target: Tensor, context: TextContext, metadata: Tensor):
        source = 0.5 * torch.randn_like(target)
        tau = torch.rand(len(target), device=target.device, dtype=target.dtype)
        time = tau[:, None, None]
        x = (1 - time) * target + time * source
        error = (self.velocity(x, tau, context, metadata).float() - (source - target).float()).square()
        return error[..., :7].mean(), error[..., 7:].mean()

    def forward(self, target: Tensor, context: TextContext, metadata: Tensor, *, return_components=False):
        pose, wrench = self.flow_losses(target, context, metadata)
        loss = pose + 0.3 * wrench
        return (loss, pose, wrench) if return_components else loss

    def sample(self, noise: Tensor, context: TextContext, metadata: Tensor, *, check=None) -> Tensor:
        predict = self.velocity if check is None else self._sampling_velocity(context, metadata, check)
        value = 0.5 * noise
        for tau in (1.0, 0.5):
            value = value - 0.5 * predict(value, value.new_full((len(value),), tau), context, metadata)
        return value


class SageVLAD0(nn.Module):
    """Use the same Sys1 cache across four causal Sys0 decision windows."""

    def __init__(
        self, text_config, sys1_low, sys1_span, pose_low, pose_span, *, arm_slots=tuple(range(25, 32))
    ):
        super().__init__()
        self.sys0 = SageVLAD0Sys0(text_config)
        self.history_condition = ContextMemory(text_config, 6)
        self.trajectory_context = ContextMemory(text_config, 7, trajectory=True, low=pose_low, span=pose_span)
        self.register_buffer("action_low", sys1_low, persistent=False)
        self.register_buffer("pose_low", pose_low, persistent=False)
        self.register_buffer("pose_span", pose_span, persistent=False)
        self.register_buffer("action_span", sys1_span, persistent=False)
        self.arm_slots = tuple(arm_slots)
        self.register_buffer("action_slots", torch.tensor(arm_slots), persistent=False)

    def forward(
        self,
        actions: Tensor,
        cache: TextContext,
        history: Tensor,
        target: Tensor,
        meta: Tensor,
        observation_pose: Tensor,
        reference_pose: Tensor,
        age: Tensor,
        *,
        return_components: bool = False,
    ):
        if history.shape[1:] != (4, 50, 13) or target.shape != history.shape:
            raise ValueError("SageVLA D0 requires four groups of 50 pose7+wrench6 points")
        if meta.shape != (*history.shape[:2], 8) or age.shape != history.shape[:2]:
            raise ValueError("SageVLA D0 requires one eight-feature metadata token per decision")
        context = self.condition(actions, cache, history[..., 7:], observation_pose, reference_pose, age)
        if return_components:
            return self.sys0(target.flatten(0, 1), context, meta.flatten(0, 1), return_components=True)
        return self.sys0(target.flatten(0, 1), context, meta.flatten(0, 1))

    def condition(self, actions, cache, wrench, observation_pose, reference_pose, age, *, check=require):
        """Build the state of one or more decisions from the same observation."""
        predicted = (actions.index_select(-1, self.action_slots).float() + 1) * self.action_span.float() / 2
        predicted = predicted + self.action_low.float()
        absolute = compose(observation_pose[:, None], predicted, check=check)
        trajectory = relative(reference_pose[:, :, None], absolute[:, None], check=check)
        offsets = torch.arange(1, 51, device=actions.device, dtype=torch.float64) / 30
        times = (offsets - age[..., None]).float()
        phases = wrench.shape[1]
        context = cache
        if phases != 1:
            context = TextContext(
                {
                    i: LayerKV(kv.key.repeat_interleave(phases, 0), kv.value.repeat_interleave(phases, 0))
                    for i, kv in cache.layers.items()
                },
                cache.mask.repeat_interleave(phases, 0),
                cache.positions.repeat_interleave(phases, 1),
            )
        rotary = self.sys0.expert.rotary_emb
        context = self.trajectory_context(
            trajectory.flatten(0, 1), context, rotary, times.flatten(0, 1), check=check
        )
        return self.history_condition(wrench.flatten(0, 1), context, rotary, check=check)

    def load_initial_state(self, state: dict[str, Tensor]) -> None:
        """Restore a SageVLA D0 initialization fitted to the same pose quantiles."""
        context = self.trajectory_context
        quantiles_match = torch.equal(state["trajectory_context.low"], context.low.cpu()) and torch.equal(
            state["trajectory_context.span"], context.span.cpu()
        )
        if not quantiles_match:
            raise ValueError("Sys0 initialization quantiles differ from the prepared dataset")
        self.load_state_dict(state, strict=True)

    @torch.no_grad()
    def initialize_expert(self, student: dict[str, Tensor]) -> None:
        """Restore the SageVLA D0 expert and its original quantile-aware pose warm start."""
        sys0 = self.sys0
        prefix = "model.qwen3_5_with_expert.action_expert."
        mapped = {name: student[prefix + name] for name in sys0.expert.state_dict()}
        sys0.expert.load_state_dict(mapped, strict=True)
        for side in ("in", "out"):
            module = getattr(sys0, f"time_{side}")
            module.load_state_dict(
                {key: student[f"model.action_time_mlp_{side}.{key}"] for key in module.state_dict()}
            )
        scale = self.pose_span / self.action_span.double()
        offset = 2 * (self.pose_low - self.action_low.double()) / self.action_span.double() + scale - 1
        if not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Incompatible source or target pose quantiles")
        weight = student["model.action_in_proj.weight"].to(scale.device).double()[:, self.arm_slots]
        sys0.state_in.weight[:, :7].copy_(weight * scale)
        sys0.state_in.bias.copy_(
            student["model.action_in_proj.bias"].to(scale.device).double() + weight @ offset
        )
        sys0.state_out.weight[:7].copy_(
            student["model.action_out_proj.weight"].to(scale.device).double()[list(self.arm_slots)]
            / scale[:, None]
        )
        sys0.state_out.bias[:7].copy_(
            student["model.action_out_proj.bias"].to(scale.device).double()[list(self.arm_slots)] / scale
        )
        sys0.state_in.weight[:, 7:].zero_()
        sys0.state_out.bias[7:].zero_()
