"""Official fixed-length padding/truncation applied after numeric FAST insertion."""
import torch

STAT_NAMES = (
    "samples", "truncated", "full_tokens", "kept_tokens", "fast_samples",
    "partial_fast", "zero_fast", "full_fast_tokens", "kept_fast_tokens", "supervised_tokens",
)


def fixed_length(tokenizer, ids, max_length, padding="max_length", truncation=True):
    # The installed TokenizersBackend cannot prepare already encoded IDs.
    # Apply its configured one-sequence side rules without re-tokenizing IDs.
    ids = list(ids)
    if tokenizer.truncation_side not in ("left", "right") or tokenizer.padding_side not in ("left", "right"):
        raise ValueError("Unsupported tokenizer truncation/padding side")
    if truncation and len(ids) > max_length:
        ids = ids[:max_length] if tokenizer.truncation_side == "right" else ids[-max_length:]
    mask = [1] * len(ids)
    if padding == "max_length" and len(ids) < max_length:
        if tokenizer.pad_token_id is None:
            raise ValueError("Tokenizer has no padding ID")
        pads = [tokenizer.pad_token_id] * (max_length - len(ids))
        zeros = [0] * len(pads)
        if tokenizer.padding_side == "right":
            ids, mask = ids + pads, mask + zeros
        else:
            ids, mask = pads + ids, zeros + mask
    return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.long)


def sequence_stats(full_ids, kept_ids, attention_mask, labels, lo, hi, has_fast):
    full_count = len(full_ids)
    kept_count = int(attention_mask.sum())
    original_fast = sum(lo <= int(x) <= hi for x in full_ids) if has_fast else 0
    retained_fast = int((((kept_ids >= lo) & (kept_ids <= hi)) & attention_mask.bool()).sum()) if has_fast else 0
    return torch.tensor([
        1, int(full_count > kept_ids.numel()), full_count, kept_count, int(has_fast),
        int(0 < retained_fast < original_fast), int(has_fast and retained_fast == 0),
        original_fast, retained_fast, int((labels[1:] != -100).sum()),
    ], dtype=torch.long)
