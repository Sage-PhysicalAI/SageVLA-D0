"""98D dimension masks and reference-compatible future-only video reduction."""

import torch


def action_mean(losses, mask):
    if losses.shape != mask.shape or mask.dtype != torch.bool or losses.ndim != 3:
        raise ValueError("action_mask_shape_or_type")
    counts = mask.sum((1, 2))
    if not bool((counts > 0).all()):
        raise ValueError("zero_action_supervision")
    return (losses.masked_fill(~mask, 0).sum((1, 2)) / counts).mean()


def future_video_mean(prediction, target, frame_pad):
    if prediction.shape != target.shape or prediction.ndim != 5:
        raise ValueError("video_latent_shape")
    batch, channels, time, height, width = prediction.shape
    if frame_pad.dtype != torch.bool or frame_pad.shape != (batch, 1 + 4 * (time - 1)):
        raise ValueError("video_padding_shape_or_type")
    valid = torch.zeros((batch, time), dtype=torch.bool, device=prediction.device)
    valid[:, 1:] = ~frame_pad[:, 1:].reshape(batch, time - 1, 4).any(-1)
    valid &= ~frame_pad[:, :1]
    loss = (prediction.float() - target.float()).square().masked_fill(~valid[:, None, :, None, None], 0)
    counts = valid.sum(1) * channels * height * width
    return (loss.sum((1, 2, 3, 4)) / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)
