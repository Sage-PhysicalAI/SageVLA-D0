"""Approved right-tail FAST truncation; all conditioning remains complete."""
from lerobot.datasets.pretraining_layout import identifier

import types
import torch

POLICY = identifier("protected-prefix-fast-tail-1536")


def install_numeric_capture(chat):
    if getattr(chat, "_tail_capture_installed", False):
        raise ValueError("fresh processor required")
    original = chat._tokenize_with_numeric_actions

    def capture(instance, *args, **kwargs):
        result = original(*args, **kwargs)
        instance._last_full_numeric_ids = result[3]
        return result

    chat._tokenize_with_numeric_actions = types.MethodType(capture, chat)
    chat._tail_capture_installed = True


def validate_sequence(chat, out, stats):
    from lerobot.utils.constants import OBS_STR

    tokenizer = chat.processor.tokenizer
    if tokenizer.truncation_side != "right" or tokenizer.padding_side != "right":
        raise ValueError("native right truncation/padding required")
    ids = out[OBS_STR + ".input_ids"]
    attention = out[OBS_STR + ".attention_mask"].bool()
    if ids.ndim != 1 or ids.numel() != 1536 or stats.shape != (10,):
        raise ValueError("trajectory1536 sequence shape")
    full, kept, fast_full, fast_kept = (int(stats[i]) for i in (2, 3, 7, 8))
    truncated = bool(int(stats[1]))
    prefix = full
    if bool(int(stats[4])):
        full_ids = chat._last_full_numeric_ids
        locations = [
            i
            for i, x in enumerate(full_ids)
            if chat.action_token_min <= x <= chat.action_token_max
        ]
        if not locations or len(locations) != fast_full:
            raise ValueError("FAST full-span evidence mismatch")
        first, last = locations[0], locations[-1]
        if locations != list(range(first, last + 1)):
            raise ValueError("FAST must be one contiguous trailing action span")
        prefix = first
        if full != len(full_ids) or ids[attention].tolist() != full_ids[:1536]:
            raise ValueError("right truncation changed retained prefix")
        if prefix >= 1536 or fast_kept <= 0:
            raise ValueError(
                "protected prompt/subtask leaves no FAST supervision; stats="
                + str(stats.tolist())
            )
        # After the action span only the existing chat terminator may remain.
        suffix = tokenizer.decode(
            full_ids[last + 1 :], skip_special_tokens=False
        ).strip()
        if suffix not in ("", "<|im_end|>", "<|endoftext|>"):
            raise ValueError("non-action suffix is not a native chat terminator")
        if fast_kept != min(fast_full, 1536 - prefix):
            raise ValueError("FAST retained count mismatch")
    elif truncated:
        raise ValueError(
            "non-FAST trajectory text/conditioning truncation forbidden; stats="
            + str(stats.tolist())
        )
    if truncated != (full > 1536) or kept != min(full, 1536):
        raise ValueError("sequence stats inconsistent")
    return dict(
        policy=POLICY,
        truncated=truncated,
        full_tokens=full,
        kept_tokens=kept,
        full_fast_tokens=fast_full,
        kept_fast_tokens=fast_kept,
        protected_prefix_tokens=prefix,
        protected_prefix_complete=True,
        state_dimensions=98,
        continuous_horizon=50,
        synthetic_eos=False,
    )
