from importlib.util import find_spec
from importlib import import_module


OPERATORS = {
    "qwen_rms_norm": ("qwen_rmsnorm", "qwen_norm", "qwen_rms_norm"),
    "qwen_rms_norm_native_factor": ("qwen_rmsnorm", "qwen_norm", "qwen_rms_norm_native_factor"),
    "rms_norm": ("rmsnorm", "norm", "rms_norm"),
    "layer_norm": ("layernorm", "norm", "layer_norm"),
    "normalize": ("norm_fusion", "norm", "normalize"),
    "linear": ("linear", "linear", "linear"),
    "rms_norm_linear": ("norm_gemm", "linear", "rms_norm_linear"),
    "packed_gate_up": ("gated_mlp", "gated_mlp", "packed_gate_up"),
    "qkv_rope": ("qkv_rope", "rope", "qkv_rope"),
    "masked_softmax": ("masked_softmax", "attention", "masked_softmax"),
    "concat_position": ("concat_position", "position", "concat_position"),
    "patch_embed": ("patch_embed", "vision", "patch_embed"),
}


def available():
    return find_spec("triton") is not None


def capabilities():
    return {"backend": "triton", "installed": available(),
            "experimental_operators": list(OPERATORS), "validated_operators": []}


def _supports(case):
    return (case.device.split(":")[0] == "cuda" and case.layout == "contiguous"
            and case.component in ("ae", "vlm", "vision", "preprocessing")
            and case.dtype in ("float16", "bfloat16", "float32")
            and all(d > 0 for d in case.shape))


def register(registry):
    """Register candidates lazily; wrappers enforce full multi-tensor contracts.

    Selection is not evidence that a shape has passed numerical/performance tests.
    """
    from ...dispatch import Implementation

    for name, (operator, module, function) in OPERATORS.items():
        def run(*args, _module=module, _function=function, **kwargs):
            implementation = import_module(f"{__package__}.{_module}")
            return getattr(implementation, _function)(*args, **kwargs)

        def supports(case, _name=name):
            if not _supports(case):
                return False
            if _name in ("linear", "rms_norm_linear", "packed_gate_up", "qkv_rope"):
                return len(case.shape) == 2 and case.dtype != "float32"
            if _name in ("rms_norm", "layer_norm", "normalize", "qwen_rms_norm", "qwen_rms_norm_native_factor"):
                return case.shape[-1] <= 16384
            if _name == "masked_softmax":
                return len(case.shape) == 2 and case.shape[-1] <= 16384
            if _name == "patch_embed":
                return len(case.shape) == 4 and case.dtype != "float32"
            return len(case.shape) == 3

        registry.register(Implementation(name, "triton", operator, supports, run))
