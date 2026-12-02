"""Folder configs share rules; cached text manifests enumerate LeRobot roots."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import os
import re

from .config import ConfigError, UniqueLoader, choice, keys, resolve, strings

DATASET_KEYS = {"id", "input", "adapter", "lerobot_version", "required_fields", "cameras",
                "schema", "output", "rules", "transforms", "episodes", "synchronization"}
COLLECTION_KEYS = {"manifest", "field_policy", "color_policy", "optional_fields", "rule_overrides"}
SIGNAL_KEYS = {"signal", "state_signal", "action_signal", "eef_signal", "joint_signal", "companion_signal"}


def _merge(common, overrides):
    result = deepcopy(common)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def manifest_roots(folder, manifest):
    folder, manifest = Path(folder).resolve(), Path(manifest)
    try:
        lines = manifest.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise ConfigError(f"Cannot read manifest {manifest}: {exc}. Run data-clean scan first.") from exc
    roots, seen = [], set()
    for line_number, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        relative = Path(line)
        root = (folder / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or not root.is_relative_to(folder):
            raise ConfigError(f"{manifest}:{line_number}: root must be relative and inside {folder}")
        if root in seen:
            raise ConfigError(f"{manifest}:{line_number}: duplicate LeRobot root {line}")
        if not (root / "meta/info.json").is_file():
            raise ConfigError(f"{manifest}:{line_number}: missing meta/info.json: {root}")
        seen.add(root)
        roots.append((relative.as_posix(), root))
    if not roots:
        raise ConfigError(f"Empty manifest: {manifest}")
    return roots


def _read_json(path, base, cache):
    if not isinstance(path, str) or not path:
        raise ConfigError("Policy path must be a nonempty string")
    path = resolve(path, base)
    if path not in cache:
        try:
            cache[path] = json.loads(Path(path).read_text())
        except (OSError, ValueError) as exc:
            raise ConfigError(f"Cannot read policy {path}: {exc}") from exc
    return cache[path]


def _adapt(dataset, root, settings, base, cache):
    """Apply existing audited exceptions, never infer absent signals from values."""
    try:
        features = json.loads((root / "meta/info.json").read_text())["features"]
    except (OSError, ValueError, KeyError) as exc:
        raise ConfigError(f"Cannot read features from {root}: {exc}") from exc
    optional = settings.get("optional_fields", [])
    strings(optional, "optional_fields")
    removed = {field for field in optional if field not in features}
    if settings.get("field_policy"):
        policy_path = resolve(settings['field_policy'], base)
        index_key = ('fields', policy_path)
        if index_key not in cache:
            policy = _read_json(settings["field_policy"], base, cache)
            if not isinstance(policy, list) or any(not isinstance(p, dict) or not isinstance(p.get("root"), str) or not isinstance(p.get("field"), str) for p in policy):
                raise ConfigError("field_policy must be an audited list of root/field records")
            index = {}
            for record in policy:
                index.setdefault(str(Path(record['root']).resolve()), set()).add(record['field'])
            cache[index_key] = index
        removed.update(cache[index_key].get(str(root), set()))
    if removed & set(dataset.get("required_fields", [])):
        raise ConfigError(f"{root}: field_policy cannot remove required fields")
    if removed - set(optional):
        raise ConfigError(f"{root}: field_policy can remove only declared optional_fields: {sorted(removed - set(optional))}")
    schema = dataset.setdefault("schema", {})
    excluded = {name for name, spec in schema.items() if spec.get("field") in removed}
    for name in excluded:
        del schema[name]
    rules = []
    for rule in dataset.get("rules", []):
        params = rule.get("params", {})
        if any(params.get(key) in excluded for key in SIGNAL_KEYS):
            continue
        if "guard_signals" in params:
            params["guard_signals"] = [name for name in params["guard_signals"] if name not in excluded]
        if rule['name'] == 'robust_boundary_static':
            params['signals'] = {name: limits for name, limits in params['signals'].items() if name not in excluded}
            if not params['signals']:
                continue
        rules.append(rule)
    dataset["rules"] = rules
    output = dataset.setdefault("output", {})
    output["drop_fields"] = list(dict.fromkeys(output.get("drop_fields", []) + sorted(removed & set(features))))
    if dataset.get("cameras") == "auto":
        dataset["cameras"] = [key for key, spec in features.items() if spec["dtype"] in {"image", "video"}]
    if "cameras" in dataset:
        strings(dataset["cameras"], "cameras")
        for rule in rules:
            if rule["name"] == "camera_count":
                params = rule.setdefault('params', {})
                if params.get('required') == 'auto':
                    params['required'] = dataset['cameras']
                if params.get('min_count') == 'auto':
                    params['min_count'] = len(dataset['cameras'])
    if settings.get("color_policy"):
        policy = _read_json(settings["color_policy"], base, cache)
        if not isinstance(policy, dict):
            raise ConfigError("color_policy must map source roots to decisions")
        entry = policy.get(str(root))
        if entry is not None:
            if not isinstance(entry, dict):
                raise ConfigError(f"{root}: invalid color_policy entry")
            choice(entry.get("decision"), ["swap_red_blue", "keep_original", "review"], "color_policy.decision")
            if entry["decision"] == "swap_red_blue":
                transforms = dataset.setdefault("transforms", [])
                if any(t["name"] in {"color_space", "swap_red_blue"} for t in transforms):
                    raise ConfigError(f"{root}: color_policy conflicts with explicit color transform")
                transforms.append({"name": "swap_red_blue", "params": {"cameras": entry.get("cameras", "all")}})
                output["video_mode"] = "reencode"


def expand_collections(config, base):
    common = config.pop("defaults", {})
    keys(common, (DATASET_KEYS - {"id", "input"}) | (COLLECTION_KEYS - {"manifest"}), "defaults")
    result, ids, roots_seen, cache = [], set(), set(), {}
    for entry in config["datasets"]:
        keys(entry, DATASET_KEYS | COLLECTION_KEYS | {"group_id", "relative_input"}, "dataset")
        group = entry.get("id")
        if not isinstance(group, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", group) or group in ids:
            raise ConfigError(f"Invalid or duplicate dataset id: {group!r}")
        ids.add(group)
        dataset = _merge(common, entry)
        settings = {key: dataset.pop(key) for key in COLLECTION_KEYS if key in dataset}
        if "manifest" not in settings:
            if settings:
                raise ConfigError(f"{group}: collection policies require a manifest")
            result.append(dataset)
            continue
        overrides = settings.get('rule_overrides', {})
        keys(overrides, [r['id'] for r in dataset.get('rules', [])], group + '.rule_overrides')
        for rule in dataset.get('rules', []):
            if rule['id'] in overrides:
                override = overrides[rule['id']]
                keys(override, ['params', 'on_hit', 'on_unable'], group + '.rule_overrides.' + rule['id'])
                rule.update(_merge(rule, override))
        if not isinstance(dataset.get("input"), str) or not dataset["input"]:
            raise ConfigError(f"{group}: input folder is required")
        if not isinstance(settings["manifest"], str) or not settings["manifest"]:
            raise ConfigError(f"{group}: manifest path is required")
        folder = Path(resolve(dataset["input"], base))
        output = Path(resolve(config['run']['output_dir'], base))
        if output == folder or output.is_relative_to(folder) or folder.is_relative_to(output):
            raise ConfigError(f'{group}: input and output directories must be independent')
        if config['run'].get('temp_dir') and Path(config['run']['temp_dir']).is_relative_to(folder):
            raise ConfigError('run.temp_dir must be outside the read-only source folder')
        for relative, root in manifest_roots(folder, resolve(settings["manifest"], base)):
            if root in roots_seen:
                raise ConfigError(f"Source root appears in multiple manifests: {root}")
            roots_seen.add(root)
            concrete = deepcopy(dataset)
            slug = re.sub(r"[^A-Za-z0-9_.-]", "_", relative)[:100]
            digest = hashlib.sha256(relative.encode()).hexdigest()[:10]
            concrete.update(id=f"{group}--{slug}-{digest}", input=str(root), group_id=group, relative_input=relative)
            _adapt(concrete, root, settings, base, cache)
            result.append(concrete)
    config["datasets"] = result
    return result


def scan_manifests(config_path):
    """Explicit discovery only; check/run never traverse collection directories."""
    import yaml
    path = Path(config_path).expanduser().resolve()
    config = yaml.load(path.read_text(), Loader=UniqueLoader)
    keys(config, ["version", "run", "defaults", "datasets"], "config")
    planned, sources, targets, ids = [], set(), set(), set()
    for entry in config["datasets"]:
        if "manifest" not in entry:
            continue
        group = entry.get("id")
        if group in ids:
            raise ConfigError(f"Duplicate dataset id: {group}")
        ids.add(group)
        folder = Path(resolve(entry["input"], path.parent))
        if not folder.is_dir():
            raise ConfigError(f"Input folder does not exist: {folder}")
        target = Path(resolve(entry["manifest"], path.parent))
        if target in targets:
            raise ConfigError(f"Duplicate manifest target: {target}")
        targets.add(target)
        sources.add(folder)
        roots = []
        for current, directories, _ in os.walk(folder, followlinks=False):
            current = Path(current)
            if (current / "meta/info.json").is_file():
                roots.append(current.relative_to(folder).as_posix())
                directories.clear()
        if not roots:
            raise ConfigError(f"No LeRobot roots found in {folder}")
        planned.append((group, folder, target, sorted(roots)))
    if not planned:
        raise ConfigError("Config contains no folder datasets with manifest paths")
    for target in targets:
        if any(target.is_relative_to(source) for source in sources):
            raise ConfigError(f"Manifest must be outside read-only source folders: {target}")
    for group, folder, target, roots in planned:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(f"# {group}: paths relative to {folder}\n" + "\n".join(roots) + "\n")
        temporary.replace(target)
    return {group: len(roots) for group, _, _, roots in planned}
