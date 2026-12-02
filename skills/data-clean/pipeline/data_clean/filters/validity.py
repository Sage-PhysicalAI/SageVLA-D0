import numpy as np
from ..types import RuleResult


def outcome(rule, mask=None, reason=None, metrics=None, hit=None):
    hit = bool(np.any(mask)) if hit is None and mask is not None else bool(hit)
    result = RuleResult(rule["id"], "hit" if hit else "passed", reason if hit else None, metrics=metrics or {})
    if hit:
        action = rule["on_hit"]
        if action == "report":
            pass
        elif action == "drop_episode":
            result.drop_episode = True
        else:
            attr = {"drop_invalid_frames": "invalid", "drop_redundant_frames": "redundant", "protect_redundancy": "protect"}[action]
            setattr(result, attr, np.asarray(mask, dtype=bool))
    return result


def unable(rule, reason):
    if rule["on_unable"] == "error":
        raise ValueError(f"{rule['id']}: unable to evaluate: {reason}")
    return RuleResult(rule["id"], "unable", reason, drop_episode=rule["on_unable"] == "drop_episode")


def check_structure(context):
    issues = []
    if context.length != context.ref.length or context.length == 0:
        issues.append(f"episode length: metadata={context.ref.length}, rows={context.length}")
    for field, spec in context.info["features"].items():
        if spec["dtype"] == "video" or field in context.dataset["output"]["drop_fields"]:
            continue
        if field not in context.table.column_names:
            issues.append(f"missing field: {field}")
            continue
        if spec["dtype"] in ["image", "string"]:
            continue
        try:
            array = context.array(field)
            shape = tuple(spec["shape"])
            expected = (context.length,) if shape == (1,) and array.ndim == 1 else (context.length, *shape)
            if array.shape != expected:
                issues.append(f"{field}: expected {expected}, got {array.shape}")
            if array.dtype.kind not in "biuf":
                issues.append(f"{field}: expected numeric dtype {spec['dtype']}")
            else:
                declared = np.dtype(spec["dtype"])
                # Arrow list conversion widens Python numbers; check the stored leaf type instead.
                stored = context.table[field].type
                while hasattr(stored, "value_type"):
                    stored = stored.value_type
                try:
                    actual = np.dtype(stored.to_pandas_dtype())
                    if actual != declared:
                        issues.append(f"{field}: expected dtype {declared}, got {actual}")
                except (NotImplementedError, TypeError):
                    issues.append(f"{field}: unsupported stored dtype {stored}")
        except (ValueError, TypeError) as exc:
            issues.append(str(exc))
    for field in context.dataset["required_fields"]:
        if field not in context.info["features"] or (context.info["features"].get(field, {}).get("dtype") != "video" and field not in context.table.column_names):
            issues.append(f"missing required field: {field}")
    for field in ["index", "episode_index", "frame_index", "timestamp", "task_index"]:
        if field not in context.table.column_names:
            issues.append(f"missing format field: {field}")
    if not issues:
        for field, expected in [("frame_index", np.arange(context.length)), ("episode_index", np.full(context.length, context.ref.episode_index))]:
            if not np.array_equal(context.array(field).reshape(-1), expected):
                issues.append(f"{field}: inconsistent original indices")
    return issues


def evaluate(context, rule):
    name, p = rule["name"], rule["params"]
    if name == "required_fields":
        issues = check_structure(context)
        return outcome(rule, reason="; ".join(issues), metrics={"issues": issues}, hit=bool(issues))
    if name == "camera_count":
        required = set(context.dataset["cameras"]) | set(p["required"])
        missing = sorted(required - set(context.cameras))
        hit = len(context.cameras) < p["min_count"] or bool(missing)
        return outcome(rule, reason="Insufficient or missing cameras", metrics={"available": context.cameras, "missing": missing}, hit=hit)
    if name == "numeric_validity":
        fields = context.dataset["required_fields"] if p["fields"] == "required" else p["fields"]
        mask = np.zeros(context.length, dtype=bool)
        for field in fields:
            data = context.array(field)
            if data.dtype.kind not in "biuf":
                return unable(rule, f"{field} is not numeric")
            mask |= ~np.isfinite(data.reshape(context.length, -1)).all(axis=1)
        result = outcome(rule, mask, "Nonfinite numeric values", {"invalid_fraction": float(mask.mean())})
        if mask.mean() > p["max_invalid_fraction"]:
            result.drop_episode = True
        return result
    if name == "timestamps":
        ts = context.timestamps
        mask = ~np.isfinite(ts) | (ts < 0)
        if len(ts) > 1:
            delta = np.diff(ts)
            bad = ~np.isfinite(delta) | (delta <= 0) | (np.abs(delta - 1 / context.info["fps"]) > p["tolerance_s"])
            mask[1:] |= bad
        return outcome(rule, mask, "Illegal or discontinuous timestamps")
    raise ValueError(f"Unknown validity rule: {name}")
