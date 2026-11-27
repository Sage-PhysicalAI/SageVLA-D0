"""Complete official-base mapping for text-state98; no new state projection."""

import torch

HEAD = "model.qwen3_5_with_expert.qwen3_5.lm_head.weight"
EMBED = "model.qwen3_5_with_expert.qwen3_5.model.language_model.embed_tokens.weight"
EXPAND = {
    "model.action_in_proj.weight": 1,
    "model.action_out_proj.weight": 0,
    "model.action_out_proj.bias": 0,
}
TEACHER = "model.wan_video_model."


def build_plan(source, target, teacher, *, initialization_seed):
    if type(initialization_seed) is not int or initialization_seed < 0:
        raise ValueError("recorded seed required")
    if any(k.startswith(TEACHER) for k in source):
        raise ValueError("unexpected base teacher payload")
    if any("state_proj" in k for k in source.keys() | target.keys()):
        raise ValueError(
            "text-state model must not contain continuous state projection"
        )
    if set(teacher) != {k for k in target if k.startswith(TEACHER)} or not teacher:
        raise ValueError("complete independent teacher required")
    if set(source) - set(target) or set(EXPAND) - set(source):
        raise ValueError("unknown or missing source entries")
    plan = []
    for key, value in target.items():
        if key.startswith(TEACHER):
            src = teacher[key]
            mode = "teacher"
            src_key = key
        elif key == EMBED and key not in source:
            if HEAD not in source or HEAD not in target:
                raise ValueError("missing tied head")
            if value is not target[HEAD] and (
                value.device.type == "meta"
                or value.data_ptr() != target[HEAD].data_ptr()
            ):
                raise ValueError("embedding/head must be tied")
            src = source[HEAD]
            mode = "tied_alias"
            src_key = HEAD
        elif key in source:
            src = source[key]
            mode = "copy"
            src_key = key
        else:
            raise ValueError("unmapped target key: " + key)
        if key in EXPAND:
            axis = EXPAND[key]
            shape = list(value.shape)
            shape[axis] = 32
            if tuple(src.shape) != tuple(shape) or value.shape[axis] != 98:
                raise ValueError("action projection shape")
            mode = "native_joint_0_16_only"
        elif src.shape != value.shape:
            raise ValueError("shape mismatch: " + key)
        if src.dtype != value.dtype:
            raise ValueError("dtype mismatch: " + key)
        plan.append((key, mode, src_key))
    return plan


@torch.no_grad()
def apply_mapping(source, target, teacher, *, initialization_seed):
    plan = build_plan(source, target, teacher, initialization_seed=initialization_seed)
    for values in (source, target, teacher):
        for key, value in values.items():
            if value.device.type == "meta" or not torch.isfinite(value).all():
                raise ValueError("unmaterialized/nonfinite: " + key)
    for key, mode, src_key in plan:
        src = (teacher if mode == "teacher" else source)[src_key]
        dst = target[key]
        if mode == "native_joint_0_16_only":
            sl = [slice(None)] * dst.ndim
            sl[EXPAND[key]] = slice(0, 16)
            dst[tuple(sl)].copy_(src[tuple(sl)])
        else:
            dst.copy_(src)
    return dict(
        seed=initialization_seed,
        mapped_tensors=len(plan),
        modes={mode: sum(p[1] == mode for p in plan) for _, mode, _ in plan},
        continuous_state_projection=False,
        dead_base_slots_16_32_copied=False,
        optimizer_loaded=False,
    )
