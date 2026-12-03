"""Bounded FP32 CE workspace; unchanged dense LM head and token supervision.

Only CE is evaluated in token tiles. No transformer activation checkpointing,
target filtering, changed reduction, vocabulary approximation or optimizer change.
The native autocast LM-head result is retained at its original precision.
"""
from lerobot.datasets.pretraining_layout import identifier

import torch
from torch.nn import functional as F
from torch.autograd.function import once_differentiable

VERSION = identifier("tiled-fp32-cross-entropy")
CHUNK_TOKENS = 64


class _TiledCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, chunk):
        if (
            logits.ndim != 3
            or labels.shape != logits.shape[:2]
            or labels.dtype != torch.long
        ):
            raise ValueError("BxSxV logits and BxS int64 labels required")
        if labels.device != logits.device or logits.shape[1] < 2 or chunk < 1:
            raise ValueError("invalid CE device, sequence or tile")
        ctx.save_for_backward(logits, labels)
        ctx.chunk = chunk
        b, s, _ = logits.shape
        out = torch.empty((b, s - 1), device=logits.device, dtype=torch.float32)
        with torch.autocast(logits.device.type, enabled=False):
            for row in range(b):
                for start in range(0, s - 1, chunk):
                    end = min(start + chunk, s - 1)
                    out[row, start:end] = F.cross_entropy(
                        logits[row, start:end].float(),
                        labels[row, start + 1 : end + 1],
                        reduction="none",
                        ignore_index=-100,
                    )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        logits, labels = ctx.saved_tensors
        # Native cast-backward returns the gradient in the LM-head output dtype.
        # The final position has no next-token objective and remains exactly zero.
        grad_logits = torch.zeros_like(logits)
        b, s, _ = logits.shape
        with torch.autocast(logits.device.type, enabled=False), torch.enable_grad():
            for row in range(b):
                for start in range(0, s - 1, ctx.chunk):
                    end = min(start + ctx.chunk, s - 1)
                    tile = logits[row, start:end].detach().float().requires_grad_(True)
                    losses = F.cross_entropy(
                        tile,
                        labels[row, start + 1 : end + 1],
                        reduction="none",
                        ignore_index=-100,
                    )
                    (gradient,) = torch.autograd.grad(
                        losses, tile, grad_output[row, start:end]
                    )
                    grad_logits[row, start:end].copy_(gradient)
                    del gradient, losses, tile
        return grad_logits, None, None


def token_cross_entropy(logits, labels):
    return _TiledCE.apply(logits, labels, CHUNK_TOKENS)


def replace_ce_source(source):
    """Fail closed if the exact original loss seam changes."""
    old = """            logits = self.qwen3_5_with_expert.qwen3_5.lm_head(prefix_out).to(dtype=torch.float32)
            labels = labels.to(device=logits.device, dtype=torch.long)
            bsize, seq_len, vocab_size = logits.shape
            logits_ar = logits[:, :-1, :].reshape(-1, vocab_size)
            labels_ar = labels[:, 1:].reshape(-1)
            loss_per_token = F.cross_entropy(
                logits_ar, labels_ar, reduction="none", ignore_index=-100
            ).reshape(bsize, seq_len - 1)"""
    new = """            logits = self.qwen3_5_with_expert.qwen3_5.lm_head(prefix_out)
            labels = labels.to(device=logits.device, dtype=torch.long)
            bsize, seq_len, vocab_size = logits.shape
            loss_per_token = token_cross_entropy(logits, labels)"""
    if source.count(old) != 1:
        raise ValueError("native CE seam changed")
    return source.replace(old, new)
