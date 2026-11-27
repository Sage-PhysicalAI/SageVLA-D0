"""Approved QC-aware FAST routing, before chat construction; no embedding.

Missing dimensions alone do not disable FAST. Caller supplies the explicit
quality decision from the prepared sample; do not infer it from wrist_hand.
"""
import torch

POLICY = 'disable-fast-on-hand-qc-degradation-v1'
FAST_KEYS = ('action.fast_tokens', 'action.qwen35_tokens',
             'action.action_text', 'action.token_mask')


def process_quality_chat98(data, metadata, *, fast, chat):
    degraded = metadata.get('hand_qc_degraded')
    if type(degraded) is not bool:
        raise ValueError('explicit hand_qc_degraded boolean required')
    if 'observation.input_ids' in data or 'VQA.labels' in data:
        raise ValueError('quality routing must precede chat construction')
    out = dict(data)
    # Drop stale products even when a caller accidentally cached a prior FAST
    # transform. Never merely mask CE while keeping bad teacher-forced tokens.
    for key in FAST_KEYS:
        out.pop(key, None)
    if not degraded:
        out = fast(out)
    out = chat(out)
    out['hand_qc_degraded'] = torch.tensor(degraded, dtype=torch.bool)
    out['fast_quality_policy_id'] = torch.tensor(1, dtype=torch.long)
    validate_quality_tokens98(out, batched=False)
    return out


def validate_quality_tokens98(data, *, batched=True, prefix='observation.'):
    ids, labels = data[prefix+'input_ids'], data['VQA.labels']
    degraded, policy = data['hand_qc_degraded'], data['fast_quality_policy_id']
    fast_mask = data[prefix+'fast_token_mask']
    expected = (ids.shape[0],) if batched else ()
    if ids.ndim != (2 if batched else 1) or labels.shape != ids.shape or fast_mask.shape != ids.shape:
        raise ValueError('quality token shape mismatch')
    if degraded.dtype != torch.bool or tuple(degraded.shape) != expected:
        raise ValueError('quality batch boolean required')
    if policy.dtype != torch.long or tuple(policy.shape) != expected or not (policy == 1).all():
        raise ValueError('quality policy mismatch')
    if fast_mask.dtype != torch.bool:
        raise ValueError('FAST mask must be boolean')
    forbidden = ((ids >= 248077) & (ids <= 250124)) | ((labels >= 248077) & (labels <= 250124)) | fast_mask
    active = degraded[:, None] if batched else degraded
    if (forbidden & active).any():
        raise ValueError('degraded window retains FAST context or targets')
    # No auxiliary labels is legal (action-only trajectory), not an invalid
    # all-ignore CE mean. The model reduces valid tokens with clamp(min=1).
    return data
