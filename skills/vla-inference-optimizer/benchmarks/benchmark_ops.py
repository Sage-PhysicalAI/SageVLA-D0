"""Synthetic parity and repeated timing; never model/service acceptance evidence."""

import argparse
import importlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vla_inference.validation.numerics import compare_outputs
from vla_inference.validation.timing import measure_wall

OPS = ("rmsnorm", "layernorm", "adaptive_norm", "residual_norm", "linear",
       "rms_norm_linear", "packed_gate_up", "qkv_rope", "masked_softmax",
       "concat_position", "patch_embed")


def workload(args):
    import torch
    from vla_inference.ops.reference import fusions as ref
    from vla_inference.ops.reference.norm import layer_norm, rms_norm
    from vla_inference.ops.transforms import fold_rms_scale, pack_gate_up

    def rand(*shape):
        return torch.randn(*shape, device=args.device, dtype=getattr(torch, args.dtype)) * .2

    m, k, n = args.m, args.k, args.n
    x = rand(m, k) if args.op not in ("masked_softmax", "concat_position", "patch_embed") else None
    w = rand(k, n) if args.op in ("linear", "rms_norm_linear", "packed_gate_up") else None
    shapes = {name: list(value.shape) for name, value in (("X", x), ("W", w)) if value is not None}
    if args.op in ("rmsnorm", "layernorm"):
        baseline = (lambda: rms_norm(x)) if args.op == "rmsnorm" else lambda: layer_norm(x)
        module, function = "norm", "rms_norm" if args.op == "rmsnorm" else "layer_norm"
        inputs, options = (x,), {}
    elif args.op == "adaptive_norm":
        scale, shift = rand(m, k), rand(m, k)
        baseline = lambda: ref.adaptive_norm(x, scale, shift)
        module, function, inputs = "norm", "normalize", (x,)
        options = dict(scale=scale, shift=shift)
    elif args.op == "residual_norm":
        residual = rand(m, k)
        baseline = lambda: (layer_norm(x + residual), x + residual)
        module, function, inputs = "norm", "normalize", (x,)
        options = dict(kind="layer", eps=1e-5, residual=residual)
    elif args.op == "linear":
        bias, residual, gate = rand(n), rand(m, n), rand(n)
        baseline = lambda: ((x @ w + bias) * gate + residual)
        module, function, inputs = "linear", "linear", (x, w, bias)
        options = dict(gate=gate, residual=residual, split_k=args.split_k, tile=tuple(args.tile),
                       num_warps=args.num_warps, num_stages=args.num_stages)
    elif args.op == "rms_norm_linear":
        gamma, bias = rand(k) + 1, rand(n)
        folded = fold_rms_scale(w, gamma)
        baseline = lambda: rms_norm(x, gamma) @ w + bias
        module, function, inputs = "linear", "rms_norm_linear", (x, folded, bias)
        options = dict(split_k=args.split_k, tile=tuple(args.tile),
                       num_warps=args.num_warps, num_stages=args.num_stages)
    elif args.op == "packed_gate_up":
        up = rand(k, n)
        packed = pack_gate_up(w, up)
        def baseline():
            gate = x @ w
            gate = (torch.nn.functional.silu(gate) if args.activation == "silu" else
                    torch.nn.functional.gelu(gate, approximate="tanh"))
            return gate * (x @ up)
        module, function, inputs = "gated_mlp", "packed_gate_up", (x, packed)
        options = dict(activation=args.activation)
        shapes["packed_weight"] = list(packed.shape)
    elif args.op == "qkv_rope":
        hq, hk, d = args.q_heads, args.kv_heads, args.head_dim
        weight = rand(k, (hq + 2 * hk) * d)
        angle = rand(m, d // 2).float()
        cosine, sine = angle.cos(), angle.sin()
        options = dict(q_heads=hq, kv_heads=hk, head_dim=d)
        def baseline():
            projected = x @ weight
            q, key, v = projected.split((hq*d, hk*d, hk*d), -1)
            from vla_inference.ops.reference.rope import rope_interleaved
            c, s = cosine[:, None], sine[:, None]
            return (rope_interleaved(q.reshape(m,hq,d).float(),c,s).to(x.dtype),
                    rope_interleaved(key.reshape(m,hk,d).float(),c,s).to(x.dtype),
                    v.reshape(m,hk,d))
        module, function, inputs = "rope", "qkv_rope", (x, weight, cosine, sine)
        shapes["W"] = list(weight.shape)
        shapes.update(options)
    elif args.op == "masked_softmax":
        logits = rand(m, n)
        prefix = max(n - 8, 0)
        valid = torch.tensor(prefix // 2, device=args.device, dtype=torch.int32)
        baseline = lambda: ref.masked_softmax(logits, valid, prefix_capacity=prefix)
        module, function, inputs = "attention", "masked_softmax", (logits, valid)
        options = dict(prefix_capacity=prefix)
        shapes = {"logits": list(logits.shape), "prefix_capacity": prefix}
    elif args.op == "concat_position":
        state, future, action, position = rand(2, 1, k), rand(3, k), rand(2, m, k), rand(m, k)
        baseline = lambda: ref.concat_position(state, future, action, position)
        module, function, inputs = "position", "concat_position", (state, future, action, position)
        options = {}
        shapes = {name: list(value.shape) for name, value in zip(
            ("state", "future", "action", "position"), inputs)}
    else:
        p, h, width = args.patch, args.height, args.width
        images, conv = rand(2, h, width, 3), rand(n, 3, p, p)
        weight = conv.permute(2, 3, 1, 0).reshape(p*p*3,n).contiguous()
        bias, position = rand(n), rand((h//p)*(width//p), n)
        def baseline():
            y = torch.nn.functional.conv2d(images.permute(0,3,1,2),conv,bias,stride=p)
            return y.flatten(2).transpose(1,2) + position
        module, function, inputs = "vision", "patch_embed", (images,weight,bias,position)
        options = dict(patch_size=p)
        shapes = {"images": list(images.shape), "W": list(weight.shape), "patch_size": p}
    if args.backend == "reference":
        candidate = baseline
    else:
        kernel = getattr(importlib.import_module("vla_inference.ops.backends.triton." + module), function)
        candidate = lambda: kernel(*inputs, **options)
    return baseline, candidate, shapes


def main(default_op="rmsnorm"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=OPS, default=default_op)
    parser.add_argument("--backend", choices=("reference", "triton", "tilelang"), default="reference")
    parser.add_argument("--component", choices=("ae", "vlm", "vision"), required=True)
    for name, default in (("m",50),("k",128),("n",128),("samples",100),("warmups",5),
                          ("repeats",3),("height",32),("width",32),("patch",4),
                          ("q-heads",4),("kv-heads",1),("head-dim",32)):
        parser.add_argument("--"+name, type=int, default=default)
    parser.add_argument("--tile", type=int, nargs=3, default=(32,64,32))
    parser.add_argument("--split-k", type=int, choices=(1,2,4,8), default=1)
    parser.add_argument("--num-warps", type=int, choices=(4,8), default=4)
    parser.add_argument("--num-stages", type=int, choices=(2,3,4), default=3)
    parser.add_argument("--activation", choices=("gelu_tanh","silu"), default="gelu_tanh")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32","float16","bfloat16"), default="float32")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--atol", type=float, required=True)
    parser.add_argument("--rtol", type=float, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.backend == "tilelang":
        parser.error("no TileLang implementation supplied")
    if min(args.m,args.k,args.n,args.samples,args.repeats,args.height,args.width,args.patch,
           args.q_heads,args.kv_heads,args.head_dim) <= 0 or args.warmups < 0:
        parser.error("dimensions/counts must be positive; warmups nonnegative")
    if args.height % args.patch or args.width % args.patch:
        parser.error("patch must divide image dimensions")
    if args.q_heads % args.kv_heads or args.head_dim % 32:
        parser.error("Hq must be divisible by Hkv; head_dim must be divisible by 32")
    import torch
    if args.backend == "triton" and not args.device.startswith("cuda"):
        parser.error("Triton requires an available CUDA device")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable; no GPU timing can be measured")
    if args.backend == "triton" and args.dtype == "float32" and args.op in (
            "linear","rms_norm_linear","packed_gate_up","qkv_rope","patch_embed"):
        parser.error("GEMM candidates require float16 or bfloat16")
    torch.manual_seed(args.seed)
    baseline, candidate, shapes = workload(args)
    sync = (lambda: torch.cuda.synchronize(args.device)) if args.device.startswith("cuda") else None
    with torch.inference_mode():
        expected, actual = baseline(), candidate()
        if isinstance(expected, tuple) and (not isinstance(actual, tuple) or len(expected) != len(actual)):
            raise ValueError("candidate output tree does not match the baseline")
        pairs = list(zip(expected, actual)) if isinstance(expected, tuple) else [(expected, actual)]
        checks = [compare_outputs(a,b,atol=args.atol,rtol=args.rtol) for a,b in pairs]
        passed = all(item["passed"] for item in checks)
        repeats = []
        if passed:
            for repeat in range(args.repeats):
                times = {}
                order = (("baseline",baseline),("candidate",candidate))
                for name, fn in order if repeat % 2 == 0 else reversed(order):
                    times[name] = measure_wall(fn,warmups=args.warmups,samples=args.samples,
                                               synchronize=sync,accelerator=sync is not None)
                repeats.append(times)
    report = {"scope":"synthetic_operator_only","backend":args.backend,"op":args.op,
              "component":args.component,"shapes":shapes,"dtype":args.dtype,"seed":args.seed,
              "tile":args.tile,"split_k":args.split_k,"torch":torch.__version__,"device":args.device,
              "num_warps":args.num_warps,"num_stages":args.num_stages,"activation":args.activation,
              "gpu":torch.cuda.get_device_name(args.device) if sync else None,
              "timing_boundary":"synchronized wall; allocation/host dispatch included; compile/packing excluded",
              "baseline":"explicit Torch expression; FP32 stats for norm and softmax",
              "numerics":checks,"passed":passed,"repeats":repeats,"target_validated":False,
              "stage_metrics":{"ae_denoising_ms":None,"vlm_ms":None,"model_ms":None,"service_ms":None}}
    if args.backend == "triton":
        import triton
        report["triton"] = triton.__version__
    rendered = json.dumps(report,indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(rendered+"\n")
    print(rendered)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
