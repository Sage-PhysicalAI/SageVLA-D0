"""Isolated state-text, foresight and CE wiring; no pretraining module mutation."""

import inspect
import textwrap
import types

import torch
from ego98_posttrain.image_pipeline import ImageChatPipeline

from .bounded_ce import replace_ce_source, token_cross_entropy
from .sequence_guard import install_numeric_capture, validate_sequence


def require_cont_config(config):
    if (config.max_state_dim, config.max_action_dim, config.chunk_size) != (98, 98, 50):
        raise ValueError("state98_action98_h50_required")
    if config.tokenize_state is not False or config.gradient_checkpointing is not False:
        raise ValueError("continuous98_without_gradient_checkpointing_required")


def require_complete_student_shapes(source, target):
    if source.keys() != target.keys() or len(source) != 953:
        raise ValueError("exact_953_continuous_student_keys_required")
    if {k for k in source if "state_proj" in k} != PROJECTION_KEYS:
        raise ValueError("exact_continuous_projection_required")
    for key in target:
        if tuple(source[key]) != tuple(target[key]):
            raise ValueError("student_shape_mismatch:" + key)


PROJECTION_KEYS = {"model.state_proj.weight", "model.state_proj.bias"}


def require_pretraining_shapes(source, target):
    if (
        len(source) != 951
        or len(target) != 953
        or set(target) - set(source) != PROJECTION_KEYS
    ):
        raise ValueError("only_two_new_projection_entries_allowed")
    if set(source) - set(target) or any("state_proj" in k for k in source):
        raise ValueError("text_source_without_projection_required")
    for key in source:
        if tuple(source[key]) != tuple(target[key]):
            raise ValueError("shared_student_shape_mismatch:" + key)
    if tuple(target["model.state_proj.weight"]) != (1024, 98) or tuple(
        target["model.state_proj.bias"]
    ) != (1024,):
        raise ValueError("projection98_to1024_required")


def foresight_output(model, suffix):
    count = model.config.num_learnable_tokens
    if suffix.shape[1] != 1 + count + model.config.chunk_size:
        raise ValueError("continuous_suffix_must_be_state_foresight_actions")
    return suffix[:, 1 : 1 + count]


def install_cont_runtime(policy):
    import video_model_v2 as video

    from lerobot.policies.internvla_a1_5 import modeling_internvla_a1_5 as stock

    require_cont_config(policy.config)
    if not hasattr(policy.model, "state_proj"):
        raise ValueError("continuous_projection_required")
    policy.model.get_learnable_token_output = types.MethodType(
        foresight_output, policy.model
    )
    before = tuple(policy.state_dict())
    source = textwrap.dedent(
        replace_ce_source(inspect.getsource(stock.InternVLAA15.forward))
    )
    seam = "        if has_video:\n"
    if source.count(seam) != 1:
        raise ValueError("stock_video_seam_changed")
    source = source.replace(
        seam, "        video_loss = torch.zeros((), device=actions.device)\n" + seam
    )
    scope = dict(
        stock.InternVLAA15.forward.__globals__, token_cross_entropy=token_cross_entropy
    )
    exec(compile(source, "<dexjoco-cont-bounded-ce>", "exec"), scope)
    bounded_forward = scope["forward"]
    source = textwrap.dedent(inspect.getsource(video.StrictVideoInternVLAA15.forward))
    seam = "output = super().forward("
    if source.count(seam) != 1:
        raise ValueError("strict_video_seam_changed")
    source = source.replace(seam, "output = bounded_forward(self, ")
    scope = dict(
        video.StrictVideoInternVLAA15.forward.__globals__,
        bounded_forward=bounded_forward,
    )
    exec(compile(source, "<dexjoco-cont-strict-video>", "exec"), scope)
    # Bind only this instance. Preserve JointModel's padded-video objective and
    # independent inference cache/masking; never replace the model class.
    policy.model.forward = types.MethodType(scope["forward"], policy.model)
    if tuple(policy.state_dict()) != before:
        raise ValueError("runtime_wiring_changed_student")
    policy.model.ce_workspace_version = "native-logits-tiled-fp32-ce-v1"


class ContinuousStateChat:
    def __init__(self, original):
        self.original = original
        if original.max_state_dim != 98 or original.tokenize_state:
            raise ValueError("continuous98_without_state_text_required")
        if original.mode == "train":
            if original.max_length != 1536:
                raise ValueError("training_context1536_required")
            install_numeric_capture(original)

    def __getattr__(self, name):
        return getattr(self.original, name)

    def __call__(self, data):
        state, mask = data["observation.state"], data["state_mask"]
        if state.shape != (98,) or mask.shape != (98,) or mask.dtype != torch.bool:
            raise ValueError("state98_mask_required")
        if not bool(torch.isfinite(state).all()) or bool(state[~mask].any()):
            raise ValueError("state_must_be_finite_and_inactive_zero")
        text = self.original._encode_state(data)
        if text != "":
            raise ValueError("continuous_route_must_not_encode_state_text")
        out = self.original(data)
        decoded = self.original.processor.tokenizer.decode(
            out["observation.input_ids"], skip_special_tokens=False
        )
        if "State:" in decoded:
            raise ValueError("unexpected_state_text_in_continuous_route")
        if not torch.equal(out["observation.state"], state):
            raise ValueError("continuous_state_changed_by_chat")
        if self.original.mode == "train":
            stats = out.get("a15_sequence_stats")
            if stats is None:
                raise ValueError("sequence_audit_required")
            validate_sequence(self.original, out, stats)
        return out


def wrap_chat(chat):
    return ContinuousStateChat(chat)


class ContinuousImageChatPipeline(ImageChatPipeline):
    def __init__(self, qwen_path, stats, *, mode="eval"):
        if mode != "eval":
            raise ValueError("image_only_text_pipeline_is_eval_only")
        super().__init__(qwen_path, stats, mode=mode)
        self.chat.tokenize_state = False
        self.chat.max_length = 1536
        self.chat = wrap_chat(self.chat)
