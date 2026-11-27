"""Independent video-loss source fix; full-model execution is not released.

Use only in a fresh process without concurrent stock constructors. No fake
context, weights, video, retry, video-loss disable or random initialization.
"""
from contextlib import contextmanager
import threading

import torch
from torch.nn import functional as F
from lerobot.policies.internvla_a1_5 import modeling_internvla_a1_5 as stock
from strict_teacher import StrictWanVideoModel

VERSION = 'ego98-strict-video-current-plus-future-v2'
LOCK = threading.RLock()


class VideoObjectiveFailure(Exception):
    """Deliberately outside the stock RuntimeError/ValueError skip handler."""


def require_loss(value):
    if not isinstance(value, torch.Tensor) or value.ndim != 0:
        raise VideoObjectiveFailure('video objective must return a scalar tensor, never None')
    if not value.is_floating_point() or not torch.isfinite(value).item():
        raise VideoObjectiveFailure('nonfinite or nonfloating video objective')
    return value


def strict_video_call(operation, *args):
    try:
        return require_loss(operation(*args))
    except VideoObjectiveFailure:
        raise
    except Exception as exc:
        # OOM, dtype, shape, kernel and teacher errors abort the step, not loss0.
        raise VideoObjectiveFailure('video objective failed; no skip/fallback') from exc


class PrecisionWanVideoModel(StrictWanVideoModel):
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        result = super().from_pretrained(*args, **kwargs)
        if result.precision != torch.bfloat16 or result.device.type != 'cuda':
            raise VideoObjectiveFailure('this version requires explicit CUDA BF16 Wan')
        # Retain official FP32 time arithmetic; promote loaded weights only.
        result.wan_model.time_embedding.float()
        result.wan_model.time_projection.float()
        result.pretrained_load_contract['video_precision_contract'] = VERSION
        return result


def require_precision(teacher):
    if not isinstance(teacher, PrecisionWanVideoModel):
        raise VideoObjectiveFailure('strict mixed-precision teacher factory required')
    wan = teacher.wan_model
    device = wan.patch_embedding.weight.device
    if device.type != 'cuda' or teacher.precision != torch.bfloat16:
        raise VideoObjectiveFailure('CUDA BF16 Wan boundary required')
    if wan.patch_embedding.weight.dtype != torch.bfloat16:
        raise VideoObjectiveFailure('Wan patch dtype changed')
    for module in (wan.time_embedding, wan.time_projection, teacher.vae.model):
        if any(p.device != device or p.dtype != torch.float32 for p in module.parameters()):
            raise VideoObjectiveFailure('FP32 time/VAE parameters or device changed')
    if teacher.vae.dtype != torch.float32 or any(
            x.device != device or x.dtype != torch.float32 for x in teacher.vae.scale):
        raise VideoObjectiveFailure('official VAE FP32 scale boundary changed')
    return device, torch.bfloat16


class StrictVideoInternVLAA15(stock.InternVLAA15):
    def __init__(self, config):
        if config.action_loss_only or config.video_loss_only or config.video_loss_weight <= 0:
            raise VideoObjectiveFailure('joint video/action objective must remain enabled')
        if config.inference_backend != 'standard' or config.compile_model:
            raise VideoObjectiveFailure('unverified alternate/compiled backend rejected')
        super().__init__(config)
        require_precision(self.wan_video_model)

    def forward(self, pixel_values, image_grid_thw, lang_tokens, lang_masks,
                state, actions, labels=None, fast_token_mask=None,
                video_frames=None, video_mask=None, noise=None, time=None):
        if self.config.action_loss_only or self.config.video_loss_only or self.config.video_loss_weight <= 0:
            raise VideoObjectiveFailure('joint video/action objective was disabled')
        # This mixed trajectory entry does not support a VQA-only/no-video batch.
        if not isinstance(video_frames, torch.Tensor) or video_frames.ndim != 5:
            raise VideoObjectiveFailure('real BxTxCxHxW video required')
        expected = (actions.shape[0], self.config.num_video_frames + 1, 3,
                    self.config.video_height, self.config.video_width)
        if tuple(video_frames.shape) != expected or not video_frames.is_floating_point():
            raise VideoObjectiveFailure('real configured video shape/float required')
        if not torch.isfinite(video_frames).all().item() or video_frames.abs().max().item() > 1:
            raise VideoObjectiveFailure('video must be finite within [-1,1]')
        if not isinstance(video_mask, torch.Tensor) or video_mask.dtype != torch.bool or tuple(video_mask.shape) != (actions.shape[0],):
            raise VideoObjectiveFailure('explicit per-sample video mask required')
        if not video_mask.any().item():
            raise VideoObjectiveFailure('no real video supervision; no zero-loss fallback')
        output = super().forward(pixel_values, image_grid_thw, lang_tokens, lang_masks,
            state, actions, labels=labels, fast_token_mask=fast_token_mask,
            video_frames=video_frames, video_mask=video_mask, noise=noise, time=time)
        require_loss(output[2])
        return output

    def _compute_video_loss(self, video_frames, learnable_out):
        return strict_video_call(self._video_objective, video_frames, learnable_out)

    def _video_objective(self, video_frames, learnable_out):
        device, dtype = require_precision(self.wan_video_model)
        b = video_frames.shape[0]
        # Context is ALWAYS the real expert output, projected by the real model.
        projection = self.learnable_to_wan_proj
        context = projection(learnable_out.to(device=projection.weight.device,
            dtype=projection.weight.dtype)).to(device=device, dtype=dtype)
        if not torch.isfinite(context).all().item():
            raise VideoObjectiveFailure('nonfinite real expert context')
        video = video_frames.permute(0, 2, 1, 3, 4).to(device=device, dtype=torch.float32)
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=False):
            clean = self.wan_video_model.encode_video(video)
            condition = self.wan_video_model.encode_video(video[:, :, 0:1])
        if not torch.isfinite(clean).all().item() or not torch.isfinite(condition).all().item():
            raise VideoObjectiveFailure('nonfinite official VAE output')
        clean, condition = clean.to(dtype), condition.to(dtype)
        # Existing scheduler, sampled timestep, noise and first-frame objective.
        timestep_id = torch.randint(0, self.fm_video_scheduler.num_train_timesteps, (b,))
        sigma = self.fm_video_scheduler.sigmas[timestep_id].to(device=device, dtype=dtype).view(b, 1, 1, 1, 1)
        timestep = self.fm_video_scheduler.timesteps[timestep_id].to(device=device, dtype=dtype)
        noise = torch.randn_like(clean)
        noisy = clean * (1 - sigma) + noise * sigma
        noisy[:, :, 0:1] = condition
        target = noise - clean
        target[:, :, 0:1] = 0
        with torch.amp.autocast('cuda', dtype=dtype):
            pred = self.wan_dit_forward(noisy, context, timestep)
        pred[:, :, 0:1] = 0
        return F.mse_loss(pred.float(), target.float(), reduction='mean')

    def wan_dit_forward(self, noisy_video_latent, wan_context, video_timestep):
        device, _ = require_precision(self.wan_video_model)
        wan = self.wan_video_model.wan_model
        if wan.freqs.device != device:
            wan.freqs = wan.freqs.to(device)
        b = noisy_video_latent.shape[0]
        x = wan.patch_embedding(noisy_video_latent)
        grid = self._wan_grid_sizes.unsqueeze(0).expand(b, -1).to(device)
        if tuple(x.shape[2:]) != tuple(self._wan_grid_sizes.tolist()):
            raise VideoObjectiveFailure('actual latent patch grid differs from model contract')
        x = x.flatten(2).transpose(1, 2)
        seq = x.shape[1]
        lengths = torch.full((b,), seq, dtype=torch.long, device=device)
        t = video_timestep.unsqueeze(1).expand(b, seq) if video_timestep.dim() == 1 else video_timestep
        with torch.amp.autocast('cuda', enabled=False):
            e = wan.time_embedding(stock.sinusoidal_embedding_1d(wan.freq_dim,
                t.flatten()).unflatten(0, (b, seq)).float().to(device))
            e0 = wan.time_projection(e).unflatten(2, (6, wan.dim))
        if e.dtype != torch.float32 or e0.dtype != torch.float32:
            raise VideoObjectiveFailure('FP32 time boundary violated')
        for block in wan.blocks:
            x = block(x, e=e0, seq_lens=lengths, grid_sizes=grid,
                      freqs=wan.freqs, context=wan_context, context_lens=None)
        x = wan.head(x, e)
        return torch.stack([u.float() for u in wan.unpatchify(x, grid)], dim=0)


@contextmanager
def strict_video_constructor_scope():
    """Temporary identities only; never mutate frozen source or running jobs."""
    with LOCK:
        model, teacher = stock.InternVLAA15, stock.WanVideoModel
        stock.InternVLAA15, stock.WanVideoModel = StrictVideoInternVLAA15, PrecisionWanVideoModel
        try:
            yield
        finally:
            stock.InternVLAA15, stock.WanVideoModel = model, teacher
