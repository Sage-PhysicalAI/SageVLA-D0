"""Independent 98D native A1.5 state-text path; no production mutation."""
from lerobot.datasets.pretraining_layout import identifier

from dataclasses import replace
import types
import torch

VERSION = identifier("aligned-state-action-cross-entropy")


def text_configuration(config):
    # This deployed config has no max_prompt_length constructor field.
    # The actual processor/collate boundary is enforced separately.
    result = replace(config, tokenize_state=True, gradient_checkpointing=False)
    if (result.max_state_dim, result.max_action_dim) != (98, 98):
        raise ValueError("state/action98 required")
    if result.frame_mode_embedding_enabled:
        raise ValueError("frame metadata remains in existing prompt")
    return result


def require_text_model(policy):
    if (
        policy.config.tokenize_state is not True
        or policy.model.config.tokenize_state is not True
    ):
        raise ValueError("both policy/model must use state text")
    if hasattr(policy.model, "state_proj"):
        raise ValueError("continuous state projection must be absent")
    return dict(
        version=VERSION,
        tokenize_state=True,
        continuous_state_projection=False,
        state_dimension=98,
        action_dimension=98,
    )


def install_text_suffix(policy):
    require_text_model(policy)

    def get_learnable_token_output(model, suffix_out):
        count = model.config.num_learnable_tokens
        if suffix_out.shape[1] != count + model.config.chunk_size:
            raise ValueError(
                "text-state suffix must contain only foresight and action tokens"
            )
        return suffix_out[:, :count]

    policy.model.get_learnable_token_output = types.MethodType(
        get_learnable_token_output, policy.model
    )
    return policy


def wrap_chat(chat):
    """Use the original encoder/processor; preserve existing metadata and masks."""
    if chat.max_state_dim != 98 or chat.max_length != 1536:
        raise ValueError("98D/1536 trajectory processor required")
    chat.tokenize_state = True
    from sequence_guard import install_numeric_capture, validate_sequence

    install_numeric_capture(chat)

    class StateTextChat:
        def __init__(self):
            self.original = chat

        def __getattr__(self, name):
            return getattr(self.original, name)

        def __call__(self, sample):
            state, mask = sample["observation.state"], sample["state_mask"]
            if state.shape != (98,) or mask.shape != (98,) or mask.dtype != torch.bool:
                raise ValueError("full state98 and mask required")
            if not torch.isfinite(state[mask]).all():
                raise ValueError("nonfinite active state")
            values = dict(sample)
            values["observation.state"] = torch.where(
                mask, state, torch.zeros_like(state)
            )
            text = self.original._encode_state(values)
            if (
                not text.startswith("State: ")
                or len(text[len("State: ") :].split()) != 98
            ):
                raise ValueError("native encoder must include all98 state dimensions")
            out = self.original(values)
            from lerobot.utils.constants import OBS_STR

            stats = out.get("a15_sequence_stats")
            if stats is None or stats.shape != (10,):
                raise ValueError("actual full/kept token evidence required")
            sequence_audit = validate_sequence(self.original, out, stats)
            out["trajectory_sequence_audit"] = sequence_audit
            decoded = self.original.processor.tokenizer.decode(
                out[OBS_STR + ".input_ids"], skip_special_tokens=False
            )
            if text not in decoded:
                raise ValueError(
                    "state text missing or truncated in actual model input"
                )
            if not torch.equal(out["state_mask"], mask):
                raise ValueError("state mask changed")
            out["state_text_audit"] = dict(
                version=VERSION,
                state_dimensions=98,
                native_encoder=True,
                full_state_visible=True,
                inactive_dimensions_zero=True,
            )
            return out

    return StateTextChat()


def install_on_fresh_input(raw):
    """Called before first activation of an independent input instance only."""
    if getattr(raw, "branch", None) is not None or getattr(
        raw, "_state_text_installed", False
    ):
        raise ValueError("fresh inactive input only")
    raw.shared.chat = wrap_chat(raw.shared.chat)
    raw._state_text_installed = True
    return raw


def conditioned_view_type(base):
    """Inject before the existing r3 condition view captures original.shared.chat."""

    class TextStateConditionedView(base):
        def __init__(self, original, release):
            install_on_fresh_input(original)
            super().__init__(original, release)

    return TextStateConditionedView


def restore_student(policy, saved):
    """Exact student restore; independently loaded frozen teacher stays external."""
    current = policy.state_dict()
    if current.keys() != saved.keys() or any("state_proj" in k for k in saved):
        raise ValueError("exact text-state student keys required")
    for key, value in current.items():
        old = saved[key]
        if old.shape != value.shape or old.dtype != value.dtype:
            raise ValueError("student shape/dtype mismatch: " + key)
    with torch.no_grad():
        for key, value in current.items():
            value.copy_(saved[key])
    if not all(
        torch.equal(value.cpu(), saved[key].cpu()) for key, value in current.items()
    ):
        raise ValueError("student restore values differ")


def wire_function(original_wire):
    """Make a private wiring function for a new worker; no global module patch."""
    import inspect
    import textwrap

    source = textwrap.dedent(inspect.getsource(original_wire))
    old = "condition_view=ConditionedInputView"
    if source.count(old) != 1:
        raise ValueError("exact condition-view injection seam required")
    source = source.replace(
        old, "condition_view=conditioned_view_type(ConditionedInputView)"
    )
    namespace = dict(
        original_wire.__globals__, conditioned_view_type=conditioned_view_type
    )
    exec(compile(source, "<new-text-state-worker-wire>", "exec"), namespace)
    return namespace[original_wire.__name__]
