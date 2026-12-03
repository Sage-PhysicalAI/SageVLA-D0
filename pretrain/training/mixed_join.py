"""Ordered true-batch join for the separately admitted M1 route.

Trajectory validation happens upstream unchanged. No raw image, metadata or
source identifier is forwarded to the model. VQA video storage is masked out.
"""
from lerobot.datasets.pretraining_layout import identifier

import torch

MODEL_KEYS = frozenset(
    (
        "observation.state",
        "action",
        "state_mask",
        "action_mask",
        "vqa_type",
        "egoverse_contract_id",
        "wrist_frame_mode_id",
        "hand_qc_degraded",
        "fast_quality_policy_id",
        "action_is_pad",
        "observation.input_ids",
        "observation.attention_mask",
        "observation.fast_token_mask",
        "observation.pixel_values",
        "observation.image_grid_thw",
        "VQA.labels",
    )
)
TOKEN_KEYS = (
    "observation.input_ids",
    "observation.attention_mask",
    "observation.fast_token_mask",
    "VQA.labels",
)


def join(samples, *, pad_token_id, padding_side="right"):
    if len(samples) != 4 or padding_side != "right":
        raise ValueError("true BS4 / right padding required")
    rows = []
    has_video = []
    for sample in samples:
        if not MODEL_KEYS <= sample.keys():
            raise ValueError("missing model fields")
        row = {k: sample[k] for k in MODEL_KEYS}
        if row["action"].shape != (50, 98) or row["observation.state"].shape != (98,):
            raise ValueError("98D H50")
        vqa = int(row["vqa_type"]) == 1
        has_video.append(not vqa)
        if vqa:
            if (
                row["action_mask"].any()
                or row["state_mask"].any()
                or row["observation.fast_token_mask"].any()
            ):
                raise ValueError("VQA must not have robot targets")
            audit = sample.get("m1_sequence_audit", {})
            supervised = int((row["VQA.labels"][1:] != -100).sum())
            if (
                audit.get("policy") != identifier("vision-language-224px-650-tokens")
                or audit.get("supervised_tokens") != supervised
            ):
                raise ValueError("VQA requires matching official650 audit")
            # H native processor/loss decides labels, including all-ignore rows.
            # Audit only; do not add a second data acceptance policy here.
            if "observation.video_frames" in sample:
                raise ValueError("VQA must not synthesize a video")
        else:
            video = sample["observation.video_frames"]
            if video.shape != (5, 3, 224, 224) or not torch.isfinite(video).all():
                raise ValueError("trajectory video contract")
            row["observation.video_frames"] = video
        for key in TOKEN_KEYS:
            tensor = row[key]
            if tensor.ndim != 1 or not 0 < tensor.numel() <= 1536:
                raise ValueError("bounded token sequence")
            fill = (
                pad_token_id
                if key == "observation.input_ids"
                else (-100 if key == "VQA.labels" else 0)
            )
            row[key] = torch.cat(
                (tensor, torch.full((1536 - tensor.numel(),), fill, dtype=tensor.dtype))
            )
        rows.append(row)
    result = {
        k: (
            torch.cat([r[k] for r in rows], 0)
            if k in ("observation.pixel_values", "observation.image_grid_thw")
            else torch.stack([r[k] for r in rows])
        )
        for k in MODEL_KEYS
    }
    if any(has_video):
        example = next(
            r["observation.video_frames"]
            for r in rows
            if "observation.video_frames" in r
        )
        result["observation.video_frames"] = torch.stack(
            [r.get("observation.video_frames", torch.zeros_like(example)) for r in rows]
        )
    if not torch.equal(result["vqa_type"] != 1, torch.tensor(has_video)):
        raise ValueError("task ordering changed")
    return result
