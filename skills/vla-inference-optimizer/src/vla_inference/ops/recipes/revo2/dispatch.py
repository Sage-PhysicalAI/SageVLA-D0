"""Shape-specific operator candidates; selection does not install a model adapter."""

from importlib import import_module
from contextlib import contextmanager
from contextvars import ContextVar
import math

from vla_inference.ops.contracts import NumericalContract, OperatorCase
from vla_inference.ops.dispatch import Implementation, Registry

NATIVE = NumericalContract("fp32", "native-bf16-intermediates", "native-tensorcore-gemm")
NORM = NumericalContract("fp32", "native-bf16-intermediates", "torch271-four-accumulator")
ELEMENTWISE = NumericalContract("fp32", "native-bf16-intermediates")
L2 = NumericalContract("fp32", "native-bf16-intermediates", "native-l2-head128")
NUMERICS = {"exact_rms": NORM, "dual_mlp": NATIVE, "dual_ab": NATIVE,
            "down16": NATIVE, "attention_gate": ELEMENTWISE, "split_l2": L2}
_registry = Registry()
_audit = ContextVar("revo2_kernel_audit", default=None)
_SPECS = {
    "exact_rms": ("rmsnorm", ("ae", "vlm")),
    "dual_mlp": ("gated_mlp", ("ae",)),
    "dual_ab": ("gdn_gates", ("ae",)),
    "attention_gate": ("attention_gate", ("ae",)),
    "split_l2": ("gdn_layout", ("ae",)),
    "down16": ("linear", ("ae_force",)),
}


def _supports(name, components, case):
    if (case.component not in components or case.dtype != "bfloat16"
            or case.device.split(":")[0] != "cuda" or case.architecture != "sm120"
            or case.compiler != "triton3.3.1" or case.numerics != NUMERICS[name]):
        return False
    if name == "exact_rms":
        lengths, hidden = ((100, 110), (256, 1024)) if case.component == "ae" else (
            (358, 365, 377, 383), (256, 2048))
        return (len(case.shape) in (3, 4) and case.shape[0] == 1 and case.shape[1] in lengths
                and case.shape[-1] in hidden and case.layout == "last-dim-contiguous"
                and len(case.strides) == len(case.shape) and case.strides[-1] == 1
                and all(stride > 0 for stride in case.strides))
    if len(case.shape) not in (2, 3, 4) or case.shape[0] != 1 and len(case.shape) > 2:
        return False
    m = case.shape[-2] if len(case.shape) == 2 else case.shape[1]
    if name == "down16":
        return case.shape == (1, 110, 3072) and case.layout == "contiguous"
    expected = {"dual_mlp": 1024, "dual_ab": 1024, "split_l2": 6144, "attention_gate": 256}[name]
    if name == "attention_gate":
        return (len(case.shape) == 4 and case.shape[1] == 8 and case.shape[2] in (100, 110)
                and case.shape[-1] == 256 and case.layout == "contiguous")
    return (len(case.shape) in (2, 3) and m in (100, 110)
            and case.shape[-1] == expected and case.layout == "contiguous")


for _name, (_operator, _components) in _SPECS.items():
    def _run(*args, _name=_name, **kw):
        return getattr(import_module(__package__ + ".triton.exact"), _name)(*args, **kw)

    _registry.register(Implementation("revo2_" + _name, "triton", _operator,
        lambda case, n=_name, c=_components: _supports(n, c, case), _run))


def run(name, component, x, *args, **kw):
    import torch
    import triton
    if torch.__version__ != "2.7.1+cu128":
        raise ValueError("Revo2 exact variants require the inspected Torch 2.7.1/cu128 numerics")
    architecture = "sm" + "".join(map(str, torch.cuda.get_device_capability(x.device))) if x.is_cuda else "cpu"
    case = OperatorCase(_SPECS[name][0], component, tuple(x.shape),
        str(x.dtype).removeprefix("torch."),
        layout=("last-dim-contiguous" if name == "exact_rms" else
                "contiguous" if x.is_contiguous() else "strided"),
        device=str(x.device), numerics=NUMERICS[name], architecture=architecture, compiler="triton" + triton.__version__,
        strides=tuple(x.stride()))
    selected = _registry.select(case, backend="triton", name="revo2_" + name)
    _validate_arguments(name, x, args, kw)
    record_variant(name, component, x)
    return selected.run(x, *args, **kw)


@contextmanager
def selection_audit(records):
    token = _audit.set(records)
    try:
        yield
    finally:
        _audit.reset(token)


def record_variant(name, component, x, *, implementation="triton"):
    records = _audit.get()
    if records is not None:
        key = f"{component}:{name}:{tuple(x.shape)}:{implementation}"
        records[key] = records.get(key, 0) + 1


def _validate_arguments(name, x, args, kw):
    import torch

    def tensor(value, shape=None, *, dtype=None, contiguous=True):
        if (not isinstance(value, torch.Tensor) or value.device != x.device
                or (dtype is not None and value.dtype != dtype)
                or (shape is not None and tuple(value.shape) != shape)
                or (contiguous and not value.is_contiguous())):
            raise ValueError(f"{name}: incompatible secondary tensor shape/device/dtype/layout")

    if name == "exact_rms":
        tensor(args[0], (x.shape[-1],))
        if args[0].dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("exact_rms: native FP32/BF16 weight required")
        if len(args) != 2 or not math.isfinite(args[1]) or args[1] <= 0:
            raise ValueError("exact_rms: finite positive native epsilon required")
        residual = kw.get("residual")
        if residual is not None:
            tensor(residual, tuple(x.shape), dtype=x.dtype)
        rope = kw.get("rope")
        if rope is not None:
            if x.ndim != 4 or x.shape[-1] != 256 or len(rope) != 2:
                raise ValueError("exact_rms: partial head256 rotary contract required")
            for value in rope:
                tensor(value, (1, x.shape[1], 64), dtype=x.dtype)
    elif name in ("dual_mlp", "dual_ab"):
        output = 3072 if name == "dual_mlp" else 16
        for weight in args[:2]:
            tensor(weight, (output, 1024), dtype=x.dtype)
        if name == "dual_ab":
            tensor(args[2], (16,))
            if args[2].dtype not in (torch.float32, torch.bfloat16):
                raise ValueError("dual_ab: native FP32/BF16 time bias required")
            tensor(args[3], (16,), dtype=torch.float32)
    elif name == "down16":
        tensor(args[0], (3072, 1024), dtype=x.dtype)
    elif name == "attention_gate":
        gate = args[0]
        tensor(gate, (1, x.shape[2], 2048), dtype=x.dtype, contiguous=False)
        if gate.stride(-1) != 1:
            raise ValueError("attention_gate: gate last dimension must be contiguous")
