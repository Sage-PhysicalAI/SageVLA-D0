"""Map every observed module/ATen operator to experience searches, including misses."""

import argparse
import json
from pathlib import Path
import sys
from functools import lru_cache

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vla_inference.experience import search


@lru_cache(maxsize=None)
def lookup(pattern, component, stage):
    return search(ROOT / "references/experiences",
                  pattern=pattern, component=component, stage=stage)


def patterns(name):
    value = name.lower()
    result = []
    for words, names in [
        (("norm", "mean", "rsqrt", "pow"), ["rmsnorm", "layernorm", "norm_fusion"]),
        (("linear", "mm", "matmul", "mlp", "addmm"), ["gemm", "gated_mlp", "bias_activation", "short_m"]),
        (("attention", "softmax", "delta"), ["attention", "prefix_mask", "prefix_kv"]),
        (("delta", "gated_delta", "linear_attn"), ["gated_delta_net", "linear_attention", "dual_projection", "state_update"]),
        (("rotary", "rope", "embedding"), ["rope", "position_embedding"]),
        (("view", "transpose", "permute", "cat", "copy", "clone", "to."), ["layout", "copy_reduction", "cross_step_reuse"]),
        (("patch", "conv"), ["patch_embed"]),
        (("learnable", "force_proj", "sinusoidal"), ["invariant_hoisting", "time_conditioning"]),
    ]:
        if any(word in value for word in words):
            result.extend(names)
    return sorted(set(result)) or [value.split(".")[-1]]


def flatten(value, prefix="arg"):
    result = {}
    if isinstance(value, dict) and "shape" in value:
        result[prefix] = value
    elif isinstance(value, dict) and value.get("kind") == "non_tensor":
        result[prefix] = value
    elif isinstance(value, (list, tuple)):
        for i, child in enumerate(value):
            result.update(flatten(child, f"{prefix}.{i}"))
    elif isinstance(value, dict):
        for k, child in value.items():
            result.update(flatten(child, f"{prefix}.{k}"))
    if not result:
        result[prefix] = {"kind": "non_tensor", "description": "empty container"}
    return result


def observed(directory):
    raw = json.loads((directory / "modules.json").read_text())
    operators = []
    for key, value in raw.items():
        component = "ae" if "action_expert" in key else "vision" if ".visual" in key else "vlm" if "qwen3_5" in key else "ae"
        item = {"id": key, "component": component,
            "source": f"{value['source']}:{value['line']}", "semantics": value["class"],
            "repeats": value["repeats"], "inputs": {**flatten(value["inputs"]), **flatten(value["kwargs"], "kw")},
            "outputs": flatten(value["outputs"], "out"),
            "cache": {"role": "request prefix read-only, AE scratch local per step" if component in ("ae", "vlm") else "none"}}
        if "gemm" in value:
            item["gemm"] = value["gemm"]
        operators.append(item)
    functional_path = directory / "operators.yaml"
    if functional_path.exists():
        operators.extend(yaml.safe_load(functional_path.read_text())["operators"])
    return operators


def build(directory, additional=(), output=None):
    operators = []
    for index, source in enumerate([directory, *additional]):
        for item in observed(source):
            item["id"] = f"fixture{index}/"+item["id"]
            item["observed_fixture_ref"] = str(source)
            item["dynamic_scope"] = "Concrete observed family; dynamic prefix lengths and graph coverage are recorded separately per active execution plan. Unvalidated families use native execution."
            operators.append(item)
    for item in operators:
        query = patterns(item["id"] + " " + item["semantics"])
        item["reviews"] = {}
        for stage in ("c", "d"):
            matches = {entry["id"]: entry for pattern in query for entry in lookup(
                pattern, item["component"], stage)}
            item["reviews"][stage] = {"experience_search": {"patterns": query, "component": item["component"],
                "stage": stage, "matched": list(matches), "variants": {k: v["variants"] for k,v in matches.items()}},
                "decision": "deferred", "reason": "Await independent target ablation; a catalog match is not acceptance."}
    output = output or directory.parent / "inventory.yaml"
    output.write_text(yaml.safe_dump({"operators": operators}, sort_keys=False))
    print(f"{output}: {len(operators)} observed entries")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--additional", type=Path, nargs="*", default=[])
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    build(args.directory, args.additional, args.output)
