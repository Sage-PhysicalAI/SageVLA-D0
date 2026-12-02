"""Bind the validated RTX 5090 inference operators only during graph capture."""

import sys
from contextlib import ExitStack, contextmanager
from functools import partial

import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from . import attention, sys1


def _bind(stack, obj, name, value):
    stack.callback(setattr, obj, name, getattr(obj, name))
    setattr(obj, name, value)


def _contiguous(op, *tensors, **options):
    return op(*(value.contiguous() for value in tensors), **options)


def _pin_fla_configs(stack):
    """Capture the same FLA launch configurations as the reference server."""
    from triton.runtime.autotuner import Autotuner, Heuristics

    seen = set()
    for name, module in tuple(sys.modules.items()):
        if not name.startswith(
            ("fla.ops.common.", "fla.ops.gated_delta_rule.", "fla.ops.utils.", "fla.modules.")
        ):
            continue
        for candidate in vars(module).values():
            while type(candidate) is Heuristics:
                candidate = candidate.fn
            if type(candidate) is not Autotuner or id(candidate) in seen:
                continue
            seen.add(id(candidate))
            if candidate.early_config_prune is not None or candidate.perf_model is not None:
                continue
            config = min(
                candidate.configs,
                key=lambda item: (
                    abs(item.num_warps - 4),
                    item.num_stages,
                    repr(sorted(item.kwargs.items())),
                ),
            )
            _bind(stack, candidate, "configs", [config])
            _bind(stack, candidate, "cache", {})


@contextmanager
def capture_operators(policy):
    device = policy.device
    if (
        not policy.use_graph
        or torch.__version__ != "2.7.1+cu128"
        or torch.cuda.get_device_capability(device) != (12, 0)
    ):
        yield
        return

    import fla
    import triton

    if fla.__version__ != "0.5.2" or triton.__version__ != "3.3.1":
        yield
        return

    from vla_inference.ops.recipes.revo2.triton.exact import dual_mlp, exact_rms
    from vla_inference.ops.recipes.revo2.triton.short_wrapper import short_gdn

    from .kernels import packed_qkv, single_chunk_gdn

    def rms(module, value):
        return exact_rms(value, module.weight, module.eps)

    def mlp(module, value):
        return module.down_proj(dual_mlp(value, module.gate_proj.weight, module.up_proj.weight))

    def rotary(value, norm, cos, sin):
        return exact_rms(value, norm.weight, norm.eps, rope=(cos, sin))

    original_project = attention.project_qkv

    def project(layer, hidden, table, positions):
        fused = rotary if hidden.shape[1] in (51, 100, 1536) else None
        projection = packed_qkv if hidden.shape[1] == 51 else None
        return original_project(layer, hidden, table, positions, fused_rotary=fused, projection=projection)

    original_residual = attention.residual_mlp

    def residual(layer, hidden, out):
        if hidden.shape[1] != 51:
            return original_residual(layer, hidden, out)
        norm = layer.post_attention_layernorm
        summed, normalized = exact_rms(out, norm.weight, norm.eps, residual=hidden)
        return summed + layer.mlp(normalized.to(layer.mlp.up_proj.weight.dtype))

    experts = (
        (policy.sys1.text_model, None),
        (policy.sys1.model.qwen3_5_with_expert.action_expert, short_gdn),
        (policy.model.sys0.expert, single_chunk_gdn),
    )
    with ExitStack() as bindings:
        _pin_fla_configs(bindings)
        for expert, gdn in experts:
            for module in expert.modules():
                if type(module) is qwen.Qwen3_5RMSNorm:
                    _bind(bindings, module, "forward", partial(rms, module))
                if gdn is not None and type(module) is qwen.Qwen3_5MLP:
                    _bind(bindings, module, "forward", partial(mlp, module))
                if gdn is not None and type(module) is qwen.Qwen3_5GatedDeltaNet:
                    _bind(bindings, module, "chunk_gated_delta_rule", partial(_contiguous, gdn))
        _bind(bindings, attention, "residual_mlp", residual)
        _bind(bindings, attention, "project_qkv", project)
        _bind(bindings, sys1, "project_qkv", project)
        yield
