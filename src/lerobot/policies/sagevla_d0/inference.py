"""Native SageVLA D0 inference with immutable Sys1 observations."""

from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen_modeling

from lerobot.datasets.sagevla_d0.episodes import SYS1_NORMALIZATION
from lerobot.datasets.sagevla_d0.observation import ObservationPreprocessor, ObservationProcessor, Quantiles
from lerobot.datasets.sagevla_d0.video import prepare_rgb

from .attention import LayerKV, TextContext
from .checkpoint import InferenceAssets
from .cuda_graph import PinnedInputs, PinnedOutputs, SampleGraph, VisionGraph, snapshot
from .hand_layout import HAND_LAYOUTS, validate_layout
from .optimization import capture_operators
from .pose import absolute_base_pose, cache_metadata
from .sys0 import SageVLAD0
from .sys1 import SageVLAD0Sys1, Sys1Inputs


@dataclass(frozen=True)
class ObservationCache:
    context: TextContext
    actions: torch.Tensor
    pose: np.ndarray
    observed_ns: int


class SageVLAD0Inference:
    def __init__(self, config: dict, device: str):
        self.device = torch.device(device)
        self.cameras = tuple(config["cameras"])
        self.prompt = config["prompt"]
        self.hand = config["hand"]
        profile = HAND_LAYOUTS[self.hand]
        self.arm_slots = tuple(config.get("arm_slots", profile.arm_slots))
        self.hand_slots = tuple(config["hand_slots"])
        self.active = list(self.arm_slots + self.hand_slots)
        self.hand_dim = len(profile.hand_slots)
        if len(self.cameras) != 3 or len(set(self.cameras)) != 3 or not self.prompt.strip():
            raise ValueError("Three ordered camera roles and a nonempty prompt are required")
        layout = {"hand": self.hand, "arm_slots": self.arm_slots, "hand_slots": self.hand_slots}
        validate_layout(profile.identity(), **layout)
        self.hand_scale = self._hand_scale(config)

        assets = InferenceAssets.load(config["assets"], list(self.cameras))
        statistics = assets.sys1_statistics
        if statistics["normalization"] != SYS1_NORMALIZATION:
            raise ValueError("Expected masked Sys1 quantiles")
        identity = statistics["identity"]
        validate_layout(assets.layout, **layout)
        validate_layout(identity, **layout)
        if "cameras" in identity and tuple(identity["cameras"]) != self.cameras:
            raise ValueError("Camera order differs from Sys1 statistics")
        if (
            self.hand == "revo2"
            and "hand_model_upper_rad" in identity
            and not np.allclose(self.hand_scale * 1000, identity["hand_model_upper_rad"])
        ):
            raise ValueError("Hand scales differ from Sys1 statistics")
        for name in ("observation.state", "action"):
            if (np.asarray(statistics["statistics"][name]["count"])[self.active] <= 0).any():
                raise ValueError("Checkpoint statistics do not support the configured arm and hand slots")
        self.state_stats = Quantiles(statistics["statistics"]["observation.state"], 98)
        self.action_stats = Quantiles(statistics["statistics"]["action"], 98)
        self.sys0_stats = Quantiles(assets.sys0_statistics, 13)
        qwen = config["assets"]["qwen"]
        self.processor = ObservationProcessor(qwen)
        self.sys1 = SageVLAD0Sys1(qwen, str(self.device))
        self.sys1.restore_student(assets.sys1)
        self.model = SageVLAD0(
            self.sys1.text_model.config,
            torch.as_tensor(self.action_stats.low[list(self.arm_slots)]),
            torch.as_tensor(self.action_stats.span[list(self.arm_slots)]),
            torch.as_tensor(self.sys0_stats.low[:7]),
            torch.as_tensor(self.sys0_stats.span[:7]),
            arm_slots=self.arm_slots,
        )
        self.model.load_initial_state(assets.sys0)
        self.model.to(self.device).requires_grad_(False).eval()
        self.sys1.requires_grad_(False).eval()
        if self.device.type == "cuda":
            # The frozen Sys1 deployment uses CUDA causal convolution. Sys0
            # and the shared training path keep the original training kernels.
            for module in self.sys1.modules():
                if type(module) is qwen_modeling.Qwen3_5GatedDeltaNet:
                    module.causal_conv1d_fn = qwen_modeling.causal_conv1d_fn
        self.identity = assets.identity
        self.use_graph = config.get("cuda_graph", self.device.type == "cuda")
        if self.use_graph and self.device.type != "cuda":
            raise ValueError("CUDA Graph sampling requires a CUDA device")
        self.sys1_graph = None
        self.sys0_graph = None
        self.sys0_output = PinnedOutputs() if self.use_graph else None
        self.preprocessing = ObservationPreprocessor(self.processor) if self.use_graph else None
        self.staging = (
            {lane: PinnedInputs(self.device) for lane in ("sys1", "sys0")} if self.use_graph else {}
        )
        self.vision_graph = VisionGraph(self.sys1.model.qwen3_5_with_expert.qwen3_5.visual)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.streams = (
            {lane: torch.cuda.Stream(self.device) for lane in ("sys1", "sys0")}
            if self.device.type == "cuda"
            else {}
        )

    def _hand_scale(self, config):
        if config["hand"] == "wuji":
            return np.ones(self.hand_dim)
        limits = np.asarray(config["revo2_limits_rad"], dtype=np.float64)
        if limits.shape != (self.hand_dim,) or not np.isfinite(limits).all() or (limits <= 0).any():
            raise ValueError("Expected positive Revo2 joint ranges in radians")
        return limits / 1000

    def observation_inputs(self, images, pose, hand):
        if hand.shape != (self.hand_dim,) or not np.isfinite(hand).all():
            raise ValueError("Invalid measured hand state")
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError("Expected a finite TCP pose")
        state = np.zeros(98, np.float32)
        state[list(self.arm_slots)] = np.r_[
            pose[:3],
            Rotation.from_quat(pose[3:], scalar_first=True).as_quat(canonical=True, scalar_first=True),
        ]
        state[list(self.hand_slots)] = hand * self.hand_scale
        state[self.active] = self.state_stats.encode(state[self.active], self.active)
        state = torch.from_numpy(state)
        if self.preprocessing is None:
            return self.processor(state, self.prompt, map(prepare_rgb, images), self.active)

        prepared = self.preprocessing(state, self.prompt, images, self.active)
        model = self.sys1.model
        token_id = model.qwen3_5_with_expert.qwen3_5.config.image_token_id
        tokens, valid = prepared["tokens"], prepared["valid"]
        prepared["indices"] = (tokens == token_id).nonzero().flatten()
        prepared["positions"], _ = model.get_position_ids(tokens[None], prepared["grids"], valid[None])
        return prepared

    def _tensor(self, value):
        return torch.as_tensor(value, device=self.device)

    def _stream(self, lane):
        return torch.cuda.stream(self.streams[lane]) if self.streams else nullcontext()

    def warmup(self):
        """Prepare CUDA kernels before accepting a timed controller."""
        image = np.zeros((224, 224, 3), np.uint8)
        pose = np.array([0.4, 0.1, 0.3, 1, 0, 0, 0], np.float32)
        hand = np.zeros(self.hand_dim, np.float32)
        history = np.broadcast_to(pose, (50, 7))
        wrench = np.zeros((50, 6), np.float32)
        with capture_operators(self):
            for _ in range(8 if self.use_graph else 1):
                cache, _ = self.infer_sys1((image,) * 3, pose, hand, 0)
                self.infer_sys0(cache, history, wrench, 100_000_000)

    def close(self):
        if self.preprocessing is not None:
            self.preprocessing.close()

    @torch.inference_mode()
    def infer_sys1(self, images, pose, hand, observed_ns, *, noise=None, prepared=None):
        pose = np.asarray(pose, dtype=np.float32)
        if prepared is None:
            prepared = self.observation_inputs(images, pose, hand)
        with (
            self._stream("sys1"),
            torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"),
        ):
            inputs = ("pixels", "grids", "tokens", "valid", "state", "action_mask")
            arrays = {name: self._input("sys1", name, prepared[name]) for name in inputs}
            for name in ("tokens", "valid", "state", "action_mask"):
                arrays[name] = arrays[name][None]
            inputs = Sys1Inputs(**arrays)
            if self.use_graph:
                tensors = self.sys1.prepare_rollout(
                    inputs, noise, prefix_data=self.encode_prefix(prepared, inputs)
                )
                if self.sys1_graph is None:
                    torch.clear_autocast_cache()
                    self.sys1_graph = SampleGraph(self.sys1.sample_rollout, tensors, (self.sys1,))
                actions, context = snapshot(*self.sys1_graph(tensors))
            else:
                actions, context = self.sys1.rollout(inputs, noise=noise)
            selected = actions[0, :, self.hand_slots].float().cpu().numpy()
            hand_targets = self.action_stats.decode(selected, list(self.hand_slots)) / self.hand_scale
        if not np.isfinite(hand_targets).all():
            raise ValueError("Sys1 produced nonfinite hand targets")
        if self.hand == "revo2":
            hand_targets = np.clip(hand_targets, 0, 1000)
        return ObservationCache(context, actions, pose.copy(), observed_ns), hand_targets.astype(np.float32)

    def encode_prefix(self, prepared, inputs):
        model = self.sys1.model
        qwen = model.qwen3_5_with_expert.qwen3_5
        visual = self.vision_graph(inputs.pixels, prepared["grids"])
        prefix = qwen.get_input_embeddings()(inputs.tokens)
        indices = prepared["indices"]
        if len(indices) != len(visual):
            raise ValueError("Image token count differs from the Qwen vision grid")
        prefix.index_copy_(1, self._input("sys1", "indices", indices), visual[None])
        valid = inputs.valid
        return prefix, valid, valid.clone(), self._input("sys1", "positions", prepared["positions"])

    def _input(self, lane, name, value):
        if self.use_graph:
            return self.staging[lane].copy(name, value)
        return self._tensor(value)

    @torch.inference_mode()
    def infer_sys0(self, cache, poses, wrench, decision_ns, *, noise=None):
        age = (decision_ns - cache.observed_ns) / 1e9
        reference = np.array(poses[-1], dtype=np.float32, copy=True)
        metadata = cache_metadata(age, cache.pose, reference)
        metadata[1:] = self.sys0_stats.encode(metadata[1:], slice(0, 7))
        force = self.sys0_stats.encode(wrench, slice(7, 13))
        with (
            self._stream("sys0"),
            torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"),
        ):
            inputs = (
                cache.actions,
                self._input("sys0", "wrench", force)[None, None],
                self._input("sys0", "cache_pose", cache.pose)[None],
                self._input("sys0", "reference_pose", reference)[None, None],
                self._input("sys0", "age", np.array([[age]], np.float64)),
                self._input("sys0", "metadata", metadata)[None],
            )
            if noise is None:
                noise = torch.randn((1, 50, 13), device=self.device)
            if self.use_graph:
                sample, valid = self.sample_sys0_graph(cache.context, inputs, noise)
                normalized, valid = self.sys0_output.copy(sample[0].float(), valid)
                if not valid.item():
                    raise ValueError("Invalid Sys0 conditioned inputs")
            else:
                context = self.model.condition(inputs[0], cache.context, *inputs[1:-1])
                normalized = self.model.sys0.sample(noise, context, inputs[-1])[0].float().cpu()
            result = self.sys0_stats.decode(normalized.numpy())
        if not np.isfinite(result).all():
            raise ValueError("Sys0 produced nonfinite outputs")
        pose = absolute_base_pose(result[:, :7], reference)
        return pose.astype(np.float32), result[:, 7:].astype(np.float32)

    def sample_sys0_graph(self, context, inputs, noise):
        indices = tuple(sorted(context.layers))
        tensors = (
            *inputs,
            noise,
            context.mask,
            context.positions,
            *(value for i in indices for value in (context.layers[i].key, context.layers[i].value)),
        )
        if self.sys0_graph is None:

            def sample(actions, force, observation, reference, age, meta, noise, mask, positions, *kv):
                predicates = []

                def check(predicate, _message):
                    predicates.append(predicate)

                layers = {index: LayerKV(kv[2 * i], kv[2 * i + 1]) for i, index in enumerate(indices)}
                cache = TextContext(layers, mask, positions)
                condition = self.model.condition(
                    actions, cache, force, observation, reference, age, check=check
                )
                result = self.model.sys0.sample(noise, condition, meta, check=check)
                return result, torch.stack(predicates).all()

            self.sys0_graph = SampleGraph(sample, tensors, (self.model,))
        return self.sys0_graph(tensors)
