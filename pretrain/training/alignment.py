"""Private fresh-worker corrections. Never patch running/global classes."""
from lerobot.datasets.pretraining_layout import identifier

import inspect
import textwrap
import types

VERSION = identifier("aligned-state-action-cross-entropy")
MAX_LENGTH = 1536


def rewrite(original, replacements, extra=None):
    source = textwrap.dedent(inspect.getsource(original))
    for before, after in replacements:
        if source.count(before) != 1:
            raise ValueError("alignment seam changed: " + before)
        source = source.replace(before, after)
    scope = dict(original.__globals__)
    scope.update(extra or {})
    exec(compile(source, "<independent-a15-alignment>", "exec"), scope)
    return scope[original.__name__]


def unclipped_fast(fast):
    base = type(fast)
    forward = rewrite(
        base.__call__,
        [
            (
                "action = action.clamp(self.fast_action_clip_min, self.fast_action_clip_max)",
                "# Native FAST sees the same normalized action as flow matching.",
            )
        ],
    )

    class NativeRangeFAST(base):
        __call__ = forward

    fast.__class__ = NativeRangeFAST
    return fast


def padded_frames(original):
    from lerobot.transforms.utils import resize_with_pad

    return rewrite(
        original,
        [
            (
                "F.interpolate(normalized.double(),size=(224,224),mode='bilinear',align_corners=False).float()",
                "resize_with_pad(normalized,224,224,mode='bilinear')",
            ),
            (
                "float32_normalization_float64_bilinear_float32_output",
                "native_float32_aspect_resize_center_pad",
            ),
            (
                "layout=self.layout,version=VERSION",
                "layout=self.layout,version=ALIGNMENT_VERSION",
            ),
        ],
        {"resize_with_pad": resize_with_pad, "ALIGNMENT_VERSION": VERSION},
    )


def install_on_fresh_input(raw):
    from state_text import wrap_chat

    if getattr(raw, "branch", None) is not None or getattr(
        raw, "_alignment_installed", False
    ):
        raise ValueError("alignment requires a fresh inactive input")
    if raw.shared.chat.max_length != 1024:
        raise ValueError("unexpected legacy processor boundary")
    raw.shared.chat.max_length = MAX_LENGTH
    raw.shared.chat = wrap_chat(raw.shared.chat)
    raw.shared.fast = unclipped_fast(raw.shared.fast)
    original_activate = raw.activate

    def activate(instance, branch):
        original_activate(branch)
        if branch == "four" and not getattr(
            instance.four, "_alignment_installed", False
        ):
            reader = instance.four
            reader._frames = types.MethodType(
                padded_frames(type(reader)._frames), reader
            )
            reader._alignment_installed = True

    raw.activate = types.MethodType(activate, raw)
    raw._alignment_installed = True
    return raw


def conditioned_view_type(base):
    class AlignedConditionedView(base):
        def __init__(self, original, release):
            install_on_fresh_input(original)
            super().__init__(original, release)

    return AlignedConditionedView


def wire_function(original):
    return rewrite(
        original,
        [
            (
                "condition_view=ConditionedInputView",
                "condition_view=conditioned_view_type(ConditionedInputView)",
            )
        ],
        {"conditioned_view_type": conditioned_view_type},
    )


def scheduler(optimizer):
    from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig

    return CosineDecayWithWarmupSchedulerConfig(
        num_warmup_steps=2000, num_decay_steps=600000, peak_lr=5e-5, decay_lr=5e-5
    ).build(optimizer, 600000)


def require_resume_contract(saved):
    expected = {
        "alignment": VERSION,
        "state_text": True,
        "max_length": MAX_LENGTH,
        "fast_clipping": False,
        "four_camera_resize": "native_aspect_pad",
        "task_reduction": "subset_mean_with_98d_masks",
        "student_entries": 951,
        "adam_entries": 949,
        "gradient_checkpointing": False,
        "trajectory_truncation": identifier("protected-prefix-fast-tail-1536"),
    }
    if saved != expected:
        raise ValueError("foreign checkpoint semantics; full resume forbidden")
    return expected
