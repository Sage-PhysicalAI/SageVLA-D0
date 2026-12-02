"""Strict YAML configuration with paths relative to the YAML file."""
from copy import deepcopy
from pathlib import Path
import math
import re

import yaml

from .filters import REGISTRY


class ConfigError(ValueError):
    pass


class UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ConfigError(f"Duplicate YAML key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def keys(value, allowed, where):
    if not isinstance(value, dict):
        raise ConfigError(f"{where}: expected a mapping")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ConfigError(f"{where}: unknown parameters {sorted(unknown)}")


def choice(value, allowed, where):
    if value not in allowed:
        raise ConfigError(f"{where}: expected one of {list(allowed)}, got {value!r}")


def number(value, where, minimum=0, integer=False, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{where}: expected a finite number")
    if value < minimum or (integer and not isinstance(value, int)) or (maximum is not None and value > maximum):
        raise ConfigError(f"{where}: invalid value {value}")


def strings(value, where):
    if not isinstance(value, list) or any(not isinstance(x, str) or not x for x in value) or len(set(value)) != len(value):
        raise ConfigError(f"{where}: expected a list of unique nonempty strings")


def resolve(path, base):
    return str((base / path).expanduser().resolve())


def load_config(source):
    if isinstance(source, dict):
        config, base = deepcopy(source), Path.cwd()
    else:
        path = Path(source).expanduser().resolve()
        try:
            config = yaml.load(path.read_text(), Loader=UniqueLoader)
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigError(f"Cannot read YAML {path}: {exc}") from exc
        base = path.parent
    keys(config, ["version", "run", "datasets", "defaults"], "config")
    if config.get("version") != 1 or isinstance(config.get("version"), bool):
        raise ConfigError("version must be 1")
    run = config.setdefault("run", {})
    defaults = {"workers": 1, "max_in_flight": None, "native_threads_per_worker": 1, "dry_run": False,
                "on_error": "continue", "diagnostics": "fast", "seed": 42,
                "temp_disk_budget_gb": 20, "frame_reasons": True, "temp_dir": None}
    keys(run, ["output_dir", *defaults], "run")
    if not isinstance(run.get("output_dir"), str) or not run["output_dir"]:
        raise ConfigError("run.output_dir is required")
    for name, value in defaults.items():
        run.setdefault(name, value)
    if run["max_in_flight"] is None:
        run["max_in_flight"] = 2 * run["workers"]
    for name in ["workers", "max_in_flight", "native_threads_per_worker"]:
        number(run[name], "run." + name, 1, integer=True)
    number(run["seed"], "run.seed", integer=True)
    number(run["temp_disk_budget_gb"], "run.temp_disk_budget_gb", 0.001)
    for name in ["dry_run", "frame_reasons"]:
        if not isinstance(run[name], bool):
            raise ConfigError(f"run.{name} must be boolean")
    choice(run["on_error"], ["continue", "fail"], "run.on_error")
    choice(run["diagnostics"], ["fast", "full"], "run.diagnostics")
    run["output_dir"] = resolve(run["output_dir"], base)
    if run['temp_dir'] is not None:
        if not isinstance(run['temp_dir'], str) or not run['temp_dir']:
            raise ConfigError('run.temp_dir must be a directory path')
        run['temp_dir'] = resolve(run['temp_dir'], base)
    datasets = config.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ConfigError("datasets must be a nonempty list")
    from .collections import expand_collections
    datasets = expand_collections(config, base)
    ids = set()
    cache_paths = set()
    for dataset in datasets:
        keys(dataset, ["id", "input", "adapter", "lerobot_version", "required_fields", "cameras", "schema", "output", "rules", "transforms", "episodes", "group_id", "relative_input", "synchronization"], "dataset")
        dsid = dataset.get("id", "")
        if not isinstance(dsid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", dsid) or dsid in ids:
            raise ConfigError(f"Invalid or duplicate dataset id: {dsid!r}")
        ids.add(dsid)
        if "group_id" in dataset:
            if not isinstance(dataset["group_id"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", dataset["group_id"]):
                raise ConfigError(f"{dsid}: invalid group_id")
            relative = dataset.get("relative_input")
            if not isinstance(relative, str) or not relative or Path(relative).is_absolute() or ".." in Path(relative).parts:
                raise ConfigError(f"{dsid}: invalid relative_input")
        if not isinstance(dataset.get("input"), str) or not dataset["input"]:
            raise ConfigError(f"{dsid}: input path is required")
        dataset["input"] = resolve(dataset["input"], base)
        output_path, input_path = Path(run["output_dir"]), Path(dataset["input"])
        if run['temp_dir'] and (input_path == Path(run['temp_dir']) or input_path in Path(run['temp_dir']).parents):
            raise ConfigError('run.temp_dir must be outside the read-only source')
        if input_path == output_path or input_path in output_path.parents or output_path in input_path.parents:
            raise ConfigError(f"{dsid}: input and output directories must be independent")
        dataset.setdefault("adapter", "lerobot")
        choice(dataset["adapter"], ["lerobot"], dsid + ".adapter")
        dataset.setdefault("lerobot_version", "v3")
        choice(dataset["lerobot_version"], ["v3", "v3.0", "v2.1"], dsid + ".lerobot_version")
        if dataset["lerobot_version"] == "v3.0":
            dataset["lerobot_version"] = "v3"
        dataset.setdefault("required_fields", ["observation.state", "action"])
        dataset.setdefault("cameras", [])
        if 'episodes' in dataset:
            if not isinstance(dataset['episodes'], list) or not dataset['episodes'] or any(type(e) is not int or e < 0 for e in dataset['episodes']) or len(set(dataset['episodes'])) != len(dataset['episodes']):
                raise ConfigError('episodes must contain unique nonnegative episode indices')
        strings(dataset["required_fields"], dsid + ".required_fields")
        strings(dataset["cameras"], dsid + ".cameras")
        if 'synchronization' in dataset:
            policy = dataset['synchronization']
            keys(policy, ['mode', 'frame_id_field', 'frame_id_base', 'missing_tail_policy', 'nonmonotonic_policy'], 'synchronization')
            choice(policy.get('mode'), ['hrdex_source_frame_id', 'feelsight_frame_index'], 'synchronization.mode')
            feelsight = policy['mode'] == 'feelsight_frame_index'
            if feelsight and (Path(dataset['input']).name != 'Feelsight_real_v1' or 'Feelsight' not in Path(dataset['input']).parts):
                raise ConfigError('Feelsight frame synchronization is restricted to Feelsight_real_v1')
            if feelsight and (policy.get('frame_id_field') != 'frame_index' or policy.get('frame_id_base') != 0):
                raise ConfigError('Feelsight requires zero-based frame_index')
            if not feelsight and policy.get('frame_id_field') != 'source_frame_id':
                raise ConfigError('HRDex requires recorded source_frame_id')
            number(policy.get('frame_id_base'), 'synchronization.frame_id_base', 0, integer=True, maximum=1)
            if not feelsight and 'HRDexDB__HRDexDB' not in Path(dataset['input']).parts:
                raise ConfigError('This synchronization exception is restricted to HRDexDB__HRDexDB')
            if 'missing_tail_policy' in policy:
                choice(policy['missing_tail_policy'], ['reject', 'drop_frames'], 'synchronization.missing_tail_policy')
            if 'nonmonotonic_policy' in policy:
                choice(policy['nonmonotonic_policy'], ['reject', 'drop_frames'], 'synchronization.nonmonotonic_policy')
        schema = dataset.setdefault("schema", {})
        if not isinstance(schema, dict):
            raise ConfigError(f"{dsid}.schema must be a mapping")
        for name, spec in schema.items():
            if name == "images":
                keys(spec, ["color_space", "pixel_range"], "schema.images")
                choice(spec.get("color_space"), ["RGB", "BGR"], "schema.images.color_space")
                if spec.get("pixel_range") != [0, 255]:
                    raise ConfigError("Only uint8 images with pixel_range [0, 255] are supported")
                continue
            keys(spec, ["field", "dims", "unit", "range", "representation", "intrinsics_for"], "schema." + name)
            if not isinstance(spec.get("field"), str):
                raise ConfigError(f"schema.{name}.field is required")
            dims = spec.get("dims")
            if not isinstance(dims, list) or not dims or any(type(d) is not int or d < 0 for d in dims) or len(set(dims)) != len(dims):
                raise ConfigError(f"schema.{name}.dims must contain unique nonnegative integers")
            choice(spec.setdefault("representation", "linear"), ["linear", "angle"], "schema." + name + ".representation")
            if spec["representation"] == "angle" and spec.get("unit") != "rad":
                raise ConfigError("Angle representation requires unit: rad")
        output = dataset.setdefault("output", {})
        output_defaults = {"gap_policy": "split", "min_segment_frames": 1, "min_segment_duration_s": None,
                           "timebase_fps": None, "drop_fields": [], "terminal_action": "preserve", "action_semantics": None, "video_mode": "reencode", "align_video_timestamps": False}
        keys(output, output_defaults, dsid + ".output")
        for name, value in output_defaults.items():
            output.setdefault(name, value)
        choice(output["gap_policy"], ["split"], "output.gap_policy")
        choice(output['video_mode'], ['reencode', 'copy_shards'], 'output.video_mode')
        if output['video_mode'] == 'copy_shards' and dataset['lerobot_version'] != 'v3':
            raise ConfigError('copy_shards video mode requires v3')
        if type(output['align_video_timestamps']) is not bool:
            raise ConfigError('output.align_video_timestamps must be boolean')
        if output['align_video_timestamps'] and (output['video_mode'] != 'copy_shards' or output['timebase_fps'] is not None or dataset.get('synchronization')):
            raise ConfigError('Timestamp alignment requires copy_shards without a timebase or synchronization override')
        if dataset.get('synchronization', {}).get('mode') == 'feelsight_frame_index' and output['video_mode'] != 'reencode':
            raise ConfigError('Feelsight per-episode video rates require reencode to the output clock')
        number(output["min_segment_frames"], "output.min_segment_frames", 1, integer=True)
        if output['min_segment_duration_s'] is not None:
            number(output['min_segment_duration_s'], 'output.min_segment_duration_s', 0.001)
        if output['timebase_fps'] is not None:
            number(output['timebase_fps'], 'output.timebase_fps', 0.001)
        strings(output["drop_fields"], "output.drop_fields")
        if set(output["drop_fields"]) & set(dataset["required_fields"]):
            raise ConfigError("Output cannot drop a required field")
        if set(output["drop_fields"]) & {"index", "episode_index", "frame_index", "timestamp", "task_index"}:
            raise ConfigError("Output cannot drop LeRobot index fields")
        choice(output["terminal_action"], ["preserve", "zero", "drop_last"], "output.terminal_action")
        if output["terminal_action"] == "zero":
            choice(output["action_semantics"], ["delta_target", "delta_current", "velocity"], "output.action_semantics")
        rules = dataset.setdefault("rules", [])
        if not isinstance(rules, list):
            raise ConfigError("rules must be a list")
        rule_ids = set()
        for rule in rules:
            keys(rule, ["id", "name", "params", "on_hit", "on_unable"], dsid + ".rule")
            rid = rule.get("id")
            if not isinstance(rid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", rid) or rid in rule_ids or rid.startswith("__"):
                raise ConfigError(f"Invalid, reserved or duplicate rule id: {rid}")
            rule_ids.add(rid)
            if rule.get("name") not in REGISTRY:
                raise ConfigError(f"{rid}: unknown rule {rule.get('name')!r}")
            spec = REGISTRY[rule["name"]]
            params = rule.setdefault("params", {})
            keys(params, [*spec.defaults, *spec.required], rid + ".params")
            for name in spec.required:
                if name not in params:
                    raise ConfigError(f"{rid}: missing parameter {name}")
            for name, value in spec.defaults.items():
                params.setdefault(name, deepcopy(value))
            rule.setdefault("on_hit", spec.actions[0])
            rule.setdefault("on_unable", "report")
            choice(rule["on_hit"], spec.actions, rid + ".on_hit")
            choice(rule["on_unable"], ["report", "drop_episode", "error"], rid + ".on_unable")
            validate_params(rule, schema)
            if params.get("cache"):
                params["cache"] = resolve(params["cache"], base)
                if params["cache"] in cache_paths:
                    raise ConfigError("Each extreme rule must use a distinct statistics cache path")
                cache_paths.add(params["cache"])
                cache_path = Path(params["cache"])
                if input_path == cache_path or input_path in cache_path.parents:
                    raise ConfigError("Statistics cache must be outside the read-only source dataset")
                if output_path == cache_path or output_path in cache_path.parents:
                    raise ConfigError("Statistics cache must be outside the task output directory")
        from .transforms import validate_transforms
        validate_transforms(dataset)
        if output['video_mode'] == 'copy_shards' and any(t['name'] in {'resize', 'swap_red_blue'} for t in dataset['transforms']):
            raise ConfigError('copy_shards cannot apply pixel-changing image transforms')
    for cache in cache_paths:
        for dataset in datasets:
            source = Path(dataset["input"])
            if source == Path(cache) or source in Path(cache).parents:
                raise ConfigError("Statistics cache must be outside every read-only source dataset")
    return config


def validate_params(rule, schema):
    p, name, rid = rule["params"], rule["name"], rule["id"]
    if name == 'robust_boundary_static':
        if not isinstance(p['signals'], dict) or not p['signals']:
            raise ConfigError(f'{rid}: signals must map declared signals to span/noise limits')
        for signal, limits in p['signals'].items():
            if signal not in schema or signal == 'images':
                raise ConfigError(f'{rid}: unknown signal {signal}')
            keys(limits, ['max_span', 'max_noise'], rid + '.' + signal)
            for key in ['max_span', 'max_noise']:
                number(limits.get(key), rid + '.' + signal + '.' + key)
        number(p['median_window'], rid + '.median_window', 1, integer=True)
        number(p['keep_frames'], rid + '.keep_frames', 0, integer=True)
        if p['median_window'] % 2 == 0:
            raise ConfigError(f'{rid}: median_window must be odd')
        if p['keep_frames'] < p['median_window'] // 2:
            raise ConfigError(f'{rid}: keep_frames must cover the median window radius')
    for key in ["signal", "state_signal", "action_signal", "eef_signal", "joint_signal", "companion_signal"]:
        if key in p and p[key] is not None and (not isinstance(p[key], str) or p[key] not in schema or p[key] == "images"):
            raise ConfigError(f"{rid}: {key} must reference a declared signal in schema")
    if "guard_signals" in p:
        strings(p["guard_signals"], rid + ".guard_signals")
        if any(s not in schema or s == "images" for s in p["guard_signals"]):
            raise ConfigError(f"{rid}: unknown guard signal")
    for key, value in p.items():
        if key in {"min_count", "before_frames", "after_frames", "keep_frames", "polyorder", "min_samples", "max_samples", "min_valid_cameras"}:
            number(value, rid + "." + key, 0 if key in {"min_count", "before_frames", "after_frames", "keep_frames", "polyorder"} else 1, integer=True)
        elif key in {"median_window", "savgol_window", "detection_width", "detection_height"}:
            number(value, rid + "." + key, 1, integer=True)
        elif key in {"max_abs_step", "max_span", "guard_max_span", "min_duration_s", "min_std", "max_eef_std", "min_joint_std", "zero_tolerance", "residual_threshold", "second_threshold", "third_threshold", "alpha", "epsilon", "abs_step_threshold", "min_laplacian_variance", "max_mean_difference", "guard_max_abs_step", "tolerance_s", "min_zero_duration_s", "companion_min_std", "min_companion_range"}:
            values = value if isinstance(value, list) else [value]
            if not values:
                raise ConfigError(f"{rid}.{key}: empty threshold")
            for v in values:
                number(v, rid + "." + key)
            if isinstance(value, list) and "signal" in p and len(value) != len(schema[p["signal"]]["dims"]):
                raise ConfigError(f"{rid}.{key}: threshold count must match selected dimensions")
        elif key in {"min_dark_fraction", "min_moving_fraction", "min_da", "max_invalid_fraction", "min_correlation"}:
            number(value, rid + "." + key, maximum=1)
    if name in {'boundary_static', 'robust_boundary_static'}:
        choice(p['boundaries'], ['both', 'start', 'end'], rid + '.boundaries')
    if name == 'signal_health':
        choice(p['check'], ['zero', 'zero_or_flat', 'flat_with_companion_motion'], rid + '.check')
        if p['check'] == 'flat_with_companion_motion' and not p['companion_signal']:
            raise ConfigError(f'{rid}: companion_signal is required for flat_with_companion_motion')
    if name == 'constant_nonzero_signal':
        if not p['companion_signal']:
            raise ConfigError(f'{rid}: companion_signal is required')
        number(p['min_duration_s'], rid + '.min_duration_s', minimum=1e-9)
        number(p['min_companion_range'], rid + '.min_companion_range', minimum=1e-9)
        if isinstance(p['min_companion_range'], list):
            raise ConfigError(f'{rid}: min_companion_range must be scalar')
    if "cameras" in p and p["cameras"] != "all":
        strings(p["cameras"], rid + ".cameras")
        if not p["cameras"]:
            raise ConfigError(f"{rid}: camera selection cannot be empty")
    if name == "numeric_validity" and p["fields"] != "required":
        strings(p["fields"], rid + ".fields")
    if name == "camera_count":
        strings(p["required"], rid + ".required")
    if "aggregation" in p:
        choice(p["aggregation"], ["any", "all"] if name == "low_variance" else ["any_required_camera", "min_valid_cameras"], rid + ".aggregation")
    if name == "eef_joint_consistency":
        choice(p["check"], ["eef_static_joints_moving", "joints_zero_eef_moving"], rid + ".check")
    if name in {"spike", "alignment"}:
        if any(p[k] % 2 == 0 for k in ["median_window", "savgol_window"]) or p["polyorder"] >= p["savgol_window"]:
            raise ConfigError(f"{rid}: smoothing windows must be odd and polyorder < savgol_window")
    if name == "spike":
        choice(p["edge"], ["exclude", "interp"], rid + ".edge")
        choice(p["short_sequence"], ["unable", "drop_episode"], rid + ".short_sequence")
        if not isinstance(p["normalize_time"], bool):
            raise ConfigError(f"{rid}: normalize_time must be boolean")
    if name == "alignment":
        choice(p["action_semantics"], ["absolute", "delta_target", "delta_current", "velocity"], rid + ".action_semantics")
        for key in ["lag_search", "allowed_lag"]:
            v = p[key]
            if not isinstance(v, list) or len(v) != 2 or any(type(x) is not int for x in v) or v[0] > v[1]:
                raise ConfigError(f"{rid}.{key}: expected ordered pair of integer lags")
        if p["lag_search"][0] > p["allowed_lag"][0] or p["lag_search"][1] < p["allowed_lag"][1]:
            raise ConfigError(f"{rid}: lag_search must include allowed_lag")
        if len(schema[p["state_signal"]]["dims"]) != len(schema[p["action_signal"]]["dims"]):
            raise ConfigError(f"{rid}: mapped state/action dimensions must match")
        state_spec, action_spec = schema[p["state_signal"]], schema[p["action_signal"]]
        if state_spec["representation"] != action_spec["representation"]:
            raise ConfigError(f"{rid}: state/action rotation representations must match")
        if p["action_semantics"] != "absolute" and state_spec["representation"] == "angle":
            raise ConfigError(f"{rid}: angle action reconstruction is not supported; use absolute actions")
    if name == "extreme":
        choice(p["zero_range"], ["skip", "error"], rid + ".zero_range")
        dims = p["exclude_dims"]
        if not isinstance(dims, list) or any(type(d) is not int or d not in schema[p["signal"]]["dims"] for d in dims):
            raise ConfigError(f"{rid}: exclude_dims must be selected source dimensions")
        if p["max_samples"] < p["min_samples"]:
            raise ConfigError(f"{rid}: max_samples must be >= min_samples")
        if p["cache"] is not None and not isinstance(p["cache"], str):
            raise ConfigError(f"{rid}: cache must be a path")
    if name == "black_frame":
        number(p["dark_pixel_threshold"], rid + ".dark_pixel_threshold", maximum=255)
