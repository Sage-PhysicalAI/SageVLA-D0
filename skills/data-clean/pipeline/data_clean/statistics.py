"""One shared pre-scan; deterministic, bounded quantile samples fixed before workers."""
import hashlib
import json
from pathlib import Path
import os
import tempfile
import time

import numpy as np

from .context import EpisodeContext
from .io import read_episode, json_read, json_write
from .filters.validity import check_structure
from .transforms import apply_derived


def prepare(dataset, info, refs, seed):
    rules = [r for r in dataset["rules"] if r["name"] == "extreme"]
    result, metrics = {}, {"statistics_reads": 0, "cache_hits": 0, "statistics_s": 0.0}
    start = time.perf_counter()
    if not rules:
        return result, metrics
    source_files = []
    for ref in refs:
        try:
            stat = ref.path.stat()
            source_files.append([str(ref.path), stat.st_size, stat.st_mtime_ns, ref.episode_index, ref.length])
        except OSError:
            source_files.append([str(ref.path), "missing"])
    pending = []
    for rule in rules:
        p = rule["params"]
        signature = hashlib.sha256(json.dumps({"files": source_files, "info": info, "schema": dataset["schema"], "required_fields": dataset["required_fields"], "derived": dataset["transforms"], "params": p, "seed": seed}, sort_keys=True).encode()).hexdigest()
        cache = Path(p["cache"]) if p["cache"] else None
        if cache and cache.exists():
            try:
                stored = json_read(cache)
            except (OSError, ValueError):
                stored = {}
            if stored.get("signature") == signature:
                result[rule["id"]] = stored["statistics"]
                metrics["cache_hits"] += 1
                continue
        pending.append({"rule": rule, "signature": signature, "cache": cache, "rng": np.random.default_rng(seed), "samples": None, "priorities": np.empty(0), "total": 0})
    for ref in refs if pending else []:
        try:
            table = read_episode(ref)
            metrics["statistics_reads"] += 1
            context = EpisodeContext(ref, table, dataset, info)
            if check_structure(context):
                continue
            table = apply_derived(table, dataset["transforms"], "check")
            context = EpisodeContext(ref, table, dataset, info)
        except (OSError, ValueError, KeyError, IndexError):
            continue
        for item in pending:
            p = item["rule"]["params"]
            data = context.signal(p["signal"])
            data = data[np.isfinite(data).all(axis=1)]
            item["total"] += len(data)
            for a in range(0, len(data), p["max_samples"]):
                part = data[a:a + p["max_samples"]]
                keys = item["rng"].random(len(part))
                merged = part if item["samples"] is None else np.concatenate([item["samples"], part])
                merged_keys = np.r_[item["priorities"], keys]
                count = min(len(merged), p["max_samples"])
                chosen = np.argpartition(merged_keys, count - 1)[:count] if count else np.empty(0, dtype=int)
                item["samples"], item["priorities"] = merged[chosen], merged_keys[chosen]
    for item in pending:
        rule, samples, total = item["rule"], item["samples"], item["total"]
        p = rule["params"]
        if total < p["min_samples"]:
            stats = {"unable": f"Insufficient valid samples: {total} < {p['min_samples']}", "samples": total}
        else:
            q01, q99 = np.quantile(samples, [0.01, 0.99], axis=0)
            span = q99 - q01
            source_dims = dataset["schema"][p["signal"]]["dims"]
            excluded = set(p["exclude_dims"])
            signal_field = dataset["schema"][p["signal"]]["field"]
            for signal_name, spec in dataset["schema"].items():
                if spec.get("field") == signal_field and signal_name == "gripper":
                    excluded.update(spec["dims"])
            active = (span > 0) & np.asarray([d not in excluded for d in source_dims])
            if p["zero_range"] == "error" and any(span[i] == 0 for i, d in enumerate(source_dims) if d not in excluded):
                raise ValueError(f"{rule['id']}: zero quantile range")
            stats = {"q01": q01.tolist(), "q99": q99.tolist(), "lower": (q01 - p["alpha"] * span).tolist(), "upper": (q99 + p["alpha"] * span).tolist(), "active": active.tolist(), "samples": len(samples), "valid_source_samples": total, "method": "uniform_priority_sample", "seed": seed, "max_samples": p["max_samples"], "excluded_source_dims": sorted(excluded)}
        result[rule["id"]] = stats
        cache = item["cache"]
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=cache.parent, prefix=cache.name + ".", delete=False) as handle:
                temporary = Path(handle.name)
            try:
                json_write(temporary, {"signature": item["signature"], "statistics": stats})
                os.replace(temporary, cache)
            finally:
                temporary.unlink(missing_ok=True)
    metrics["statistics_s"] = time.perf_counter() - start
    return result, metrics
