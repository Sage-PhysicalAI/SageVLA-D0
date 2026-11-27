from __future__ import annotations

import torch
from torch import nn

ACTION_TOKEN_MIN = 248077
ACTION_TOKEN_MAX = 250124
NUM_ACTION_TOKENS = ACTION_TOKEN_MAX - ACTION_TOKEN_MIN + 1
A15_MODEL_VOCAB_SIZE = 250368

def get_action_tokens() -> list[str]:
    return [f"<robot_action_{i}>" for i in range(NUM_ACTION_TOKENS)]


def _validate_action_token_ids(tokenizer) -> None:
    ids = [tokenizer.convert_tokens_to_ids(token) for token in get_action_tokens()]
    expected = list(range(ACTION_TOKEN_MIN, ACTION_TOKEN_MAX + 1))
    if ids != expected:
        known_ids = [idx for idx in ids if isinstance(idx, int)]
        got = f"[{min(known_ids)}, {max(known_ids)}]" if known_ids else "no valid ids"
        raise ValueError(
            "Qwen3.5 action token ids mismatch: expected "
            f"[{ACTION_TOKEN_MIN}, {ACTION_TOKEN_MAX}], got {got}."
        )


def _init_new_rows(weight: torch.Tensor, start: int) -> None:
    if start >= weight.shape[0]:
        return
    with torch.no_grad():
        ref = weight[:start].mean(dim=0, keepdim=True)
        weight[start:].copy_(ref.expand_as(weight[start:]))


def _resize_lm_head(model: nn.Module, target_size: int, old_size: int) -> None:
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None or lm_head.weight.shape[0] >= target_size:
        return

    new_head = nn.Linear(
        lm_head.in_features,
        target_size,
        bias=lm_head.bias is not None,
        device=lm_head.weight.device,
        dtype=lm_head.weight.dtype,
    )
    with torch.no_grad():
        new_head.weight[:old_size].copy_(lm_head.weight)
        _init_new_rows(new_head.weight, old_size)
        if lm_head.bias is not None:
            new_head.bias[:old_size].copy_(lm_head.bias)
            new_head.bias[old_size:].zero_()
    model.lm_head = new_head


def ensure_qwen35_action_tokens(tokenizer, model: nn.Module | None = None) -> None:
    # Action labels are supplied by FAST and injected numerically by the A1.5
    # chat transform.  The Qwen tokenizer is text-only and must never be
    # mutated or used to infer/reorder the A1.5 action interval.
    if model is not None:
        rows = model.get_input_embeddings().weight.shape[0]
        if rows <= ACTION_TOKEN_MAX:
            raise ValueError("Qwen input embeddings do not cover A1.5 action-token IDs")
