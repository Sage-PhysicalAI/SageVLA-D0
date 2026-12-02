from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from data_clean.config import ConfigError, load_config
from data_clean.context import EpisodeContext
from data_clean.demo import create_demo
from data_clean.engine import run, preflight, RunFailed, _round_robin
from data_clean.filters import evaluate
from data_clean.io import inspect_dataset, read_episode, safe_path, json_read, jsonl_read, validate_output
from data_clean.statistics import prepare
from data_clean.types import RuleResult, merge_results, EpisodeRef


@pytest.fixture
def example(tmp_path):
    path = create_demo(tmp_path / "demo", video=True, lerobot_version="v2.1")
    return load_config(path)


def rows(directory):
    return jsonl_read(Path(directory) / "demo/episodes.jsonl")


def rule(config, name, params, action="drop_episode", rid=None):
    config["datasets"][0]["rules"] = [{"id": rid or name, "name": name, "params": params, "on_hit": action}]
    resolved = load_config(config)
    config.clear()
    config.update(resolved)
    return config["datasets"][0]["rules"][0]


def context_for(config, state, action=None, timestamps=None):
    state = np.asarray(state, dtype=float)
    if state.ndim == 1:
        state = state[:, None]
    n = len(state)
    dataset = deepcopy(config["datasets"][0])
    dataset["schema"] = {"joint": {"field": "observation.state", "dims": [0], "unit": "rad", "representation": "linear"}, "action": {"field": "action", "dims": [0], "representation": "linear"}}
    table = pa.table({"observation.state": state.tolist(), "action": state.tolist() if action is None else np.asarray(action).reshape(n, -1).tolist(), "timestamp": np.arange(n) / 10 if timestamps is None else timestamps})
    return EpisodeContext(EpisodeRef("demo", 0, Path("unused"), n), table, dataset, {"fps": 10, "features": {} })


def test_priority_and_segments():
    hard = np.zeros(12, bool); hard[5] = True
    soft = np.zeros(12, bool); soft[3:8] = True
    protect = np.zeros(12, bool); protect[4:7] = True
    segments, stats = merge_results([RuleResult("a", invalid=hard), RuleResult("b", redundant=soft), RuleResult("c", protect=protect)], 12, 1)
    assert segments == [(0, 3), (4, 5), (6, 7), (8, 12)]
    assert stats["removed_frames"] == 3
    assert merge_results([RuleResult("drop", drop_episode=True), RuleResult("protect", protect=np.ones(12, bool))], 12, 1)[0] == []
    assert merge_results([RuleResult("x", invalid=hard)], 12, 6)[0] == [(6, 12)]


@pytest.mark.parametrize("mutation", [
    lambda c: c["run"].update(workers=0),
    lambda c: c["run"].update(typo=True),
    lambda c: c["datasets"][0]["rules"][0].update(name="unknown"),
    lambda c: c["datasets"][0]["rules"][0].update(params={"typo": 1}),
    lambda c: c["datasets"][0]["output"].update(gap_policy="join"),
    lambda c: c["datasets"][0]["output"].update(drop_fields=["action"]),
    lambda c: c["datasets"][0]["rules"][1]["params"].update(before_frames=-1),
    lambda c: c["datasets"][0]["rules"][1].update(on_hit="drop_invalid_frames"),
    lambda c: c["datasets"].append(deepcopy(c["datasets"][0])),
    lambda c: c["run"].update(output_dir=c["datasets"][0]["input"] + "/output"),
])
def test_invalid_configuration(example, mutation):
    mutation(example)
    with pytest.raises(ConfigError):
        load_config(example)


def test_duplicate_yaml_and_relative_paths(tmp_path):
    p = tmp_path / "clean.yaml"
    p.write_text("version: 1\nversion: 1\n")
    with pytest.raises(ConfigError, match="Duplicate"):
        load_config(p)
    p.write_text("version: 1\nrun: {output_dir: out}\ndatasets: [{id: a, input: raw}]\n")
    c = load_config(p)
    assert c["run"]["output_dir"] == str(tmp_path / "out")
    assert c["datasets"][0]["input"] == str(tmp_path / "raw")


def test_export_video_maps_stats_and_shared_decode(example):
    # Add a second quality rule: it must share the original source decode.
    example["datasets"][0]["rules"].append({"id": "blur", "name": "blur_frame", "params": {"min_laplacian_variance": 0}, "on_hit": "drop_invalid_frames"})
    before = {str(p): p.read_bytes() for p in Path(example["datasets"][0]["input"]).rglob("*") if p.is_file()}
    summary = run(example)
    assert summary["status"] == "success"
    ds = summary["datasets"]["demo"]
    assert (ds["kept_episodes"], ds["dropped_episodes"], ds["failed_episodes"]) == (2, 1, 0)
    assert ds["source_reads"] == 3
    assert ds["source_decode_calls"] == 2
    report = rows(summary["output_dir"])
    assert report[0]["segments"] == [[7, 16], [17, 34]]
    mapping = pq.read_table(Path(summary["output_dir"]) / "demo/source_map.parquet").to_pylist()
    assert not any(r["source_episode"] == 0 and r["source_frame"] == 16 for r in mapping)
    assert not any(r["source_episode"] == 2 and r["source_frame"] == 28 for r in mapping)
    assert all(r["source_timestamp"] == pytest.approx(r["source_frame"] / 10) for r in mapping)
    root = Path(summary["output_dir"]) / "demo/dataset"
    info = json_read(root / "meta/info.json")
    validate_output(root, info)
    for meta in jsonl_read(root / "meta/episodes_stats.jsonl"):
        table = pq.read_table(safe_path(root, info["data_path"], meta["episode_index"], info["chunks_size"]))
        assert np.asarray(meta["stats"]["observation.state"]["mean"]) == pytest.approx(np.asarray(table["observation.state"].to_pylist()).mean(axis=0))
        assert np.shape(meta["stats"]["observation.images.front"]["mean"]) == (3, 1, 1)
    assert before == {str(p): p.read_bytes() for p in Path(example["datasets"][0]["input"]).rglob("*") if p.is_file()}
    assert not (Path(summary["output_dir"]) / ".episodes").exists()
    with pytest.raises(ConfigError, match="already exists"):
        run(example)


def test_multiworker_multidataset_determinism(example):
    second = deepcopy(example["datasets"][0]); second["id"] = "second"
    example["datasets"].append(second)
    expected = run(example)
    example["run"].update(workers=2, max_in_flight=2, output_dir=str(Path(example["run"]["output_dir"]).parent / "parallel"))
    actual = run(example)
    for dsid in ["demo", "second"]:
        a = jsonl_read(Path(expected["output_dir"]) / dsid / "episodes.jsonl")
        b = jsonl_read(Path(actual["output_dir"]) / dsid / "episodes.jsonl")
        assert [(r["source_episode"], r["status"], r["segments"], r["rules"]) for r in a] == [(r["source_episode"], r["status"], r["segments"], r["rules"]) for r in b]
        assert pq.read_table(Path(expected["output_dir"]) / dsid / "source_map.parquet").equals(pq.read_table(Path(actual["output_dir"]) / dsid / "source_map.parquet"))
    _, inputs = preflight({**example, "run": {**example["run"], "output_dir": example["run"]["output_dir"] + "next"}})
    assert [ref.dataset_id for ref in _round_robin(inputs)] == ["demo", "second"] * 3


def test_dry_run_skips_output_transforms(example):
    example["run"]["dry_run"] = True
    example["datasets"][0]["transforms"] = [{"name": "prompt", "params": {"mode": "mapping", "target_language": "en", "mapping": {}}}]
    summary = run(example)
    directory = Path(summary["output_dir"]) / "demo"
    assert not (directory / "dataset").exists()
    assert not (directory / "source_map.parquet").exists()
    assert not (directory / "prompt_cache.jsonl").exists()
    assert summary["datasets"]["demo"]["source_decode_calls"] == 2
    assert summary["datasets"]["demo"]["retained_frames"] == 52


@pytest.mark.parametrize("missing_field", ["action", "timestamp"])
def test_missing_field_drops_episode(example, missing_field):
    dataset = example["datasets"][0]
    info, refs, _ = inspect_dataset(dataset)
    table = read_episode(refs[0]).drop([missing_field])
    pq.write_table(table, refs[0].path)
    summary = run(example)
    assert summary["datasets"]["demo"]["dropped_episodes"] == 2
    assert summary["datasets"]["demo"]["failed_episodes"] == 0
    assert rows(summary["output_dir"])[0]["rules"][0]["status"] == "hit"


def test_worker_failure_continue_and_fail(example):
    _, refs, _ = inspect_dataset(example["datasets"][0])
    refs[0].path.write_bytes(b"bad parquet")
    summary = run(example)
    assert summary["status"] == "partial_failure"
    assert rows(summary["output_dir"])[0]["error"]["stage"] == "read"
    example["run"].update(on_error="fail", output_dir=example["run"]["output_dir"] + "_fail")
    with pytest.raises(RunFailed) as error:
        run(example)
    assert error.value.summary["status"] == "failed"
    assert error.value.summary["datasets"]["demo"]["not_processed_episodes"] == 2


def test_bad_video_and_full_diagnostics(example):
    dataset = example["datasets"][0]
    info, _, _ = inspect_dataset(dataset)
    safe_path(dataset["input"], info["video_path"], 0, 1000, "observation.images.front").write_bytes(b"bad mp4")
    example["run"]["diagnostics"] = "full"
    summary = run(example)
    first = rows(summary["output_dir"])[0]
    assert first["status"] == "dropped"
    assert first["metrics"]["video_errors"]
    assert any(r["id"] == "black" and r["invalid_frames"] == 40 for r in first["rules"])
    assert summary["datasets"]["demo"]["source_decode_calls"] == 3


def test_all_dropped_is_readable_empty_dataset(example):
    example["datasets"][0]["output"]["min_segment_frames"] = 100
    summary = run(example)
    root = Path(summary["output_dir"]) / "demo/dataset"
    assert summary["datasets"]["demo"]["output_segments"] == 0
    validate_output(root, json_read(root / "meta/info.json"))
    assert pq.read_table(root.parent / "source_map.parquet").num_rows == 0


def test_short_spike_and_detected_spike(example):
    configured = rule(example, "spike", {"signal": "joint", "residual_threshold": 1, "second_threshold": 1, "third_threshold": 1}, "drop_invalid_frames")
    assert evaluate(context_for(example, [0, 1, 2]), configured).status == "unable"
    signal = np.linspace(0, 1, 40); signal[20] += 10
    result = evaluate(context_for(example, signal), configured)
    assert result.status == "hit" and result.invalid[20]
    ctx = context_for(example, signal)
    a = ctx.smooth("joint", 5, 7, 2); b = ctx.smooth("joint", 5, 7, 2)
    assert a is b
    assert not a.flags.writeable


def test_alignment_positive_lag_and_unable(example):
    example["datasets"][0]["schema"]["action_signal"] = {"field": "action", "dims": [0]}
    configured = rule(example, "alignment", {"state_signal": "joint", "action_signal": "action_signal", "action_semantics": "absolute", "lag_search": [-5, 5], "allowed_lag": [0, 3]})
    action = np.sin(np.linspace(0, 12, 120))
    state = np.r_[np.repeat(action[0], 3), action[:-3]]
    context = context_for(example, state, action)
    context.dataset["schema"]["action_signal"] = context.dataset["schema"]["action"]
    result = evaluate(context, configured)
    assert result.metrics["best_lag"] == 3
    assert result.metrics["da"] > 0.98
    assert result.status == "passed"
    constant = context_for(example, np.zeros(40))
    constant.dataset["schema"]["action_signal"] = constant.dataset["schema"]["action"]
    assert evaluate(constant, configured).status == "unable"


def test_quantile_cache_and_zero_range(example, tmp_path):
    configured = rule(example, "extreme", {"signal": "joint", "min_samples": 10, "max_samples": 20, "cache": str(tmp_path / "stats.json")}, "drop_invalid_frames")
    dataset = example["datasets"][0]
    info, refs, _ = inspect_dataset(dataset)
    a, metrics = prepare(dataset, info, refs, 42)
    b, hit = prepare(dataset, info, refs, 42)
    assert a == b and hit["cache_hits"] == 1
    assert a["extreme"]["samples"] == 20
    refs[0].path.touch()
    c, changed = prepare(dataset, info, refs, 42)
    assert changed["cache_hits"] == 0
    dataset["schema"]["joint"]["dims"] = [0]
    dataset["rules"][0]["params"]["zero_range"] = "error"
    for ref in refs:
        table = read_episode(ref)
        values = np.asarray(table["observation.state"].to_pylist()); values[:, 0] = 0
        table = table.set_column(table.column_names.index("observation.state"), "observation.state", pa.array(values.tolist(), type=table["observation.state"].type))
        pq.write_table(table, ref.path)
    with pytest.raises(ValueError, match="zero quantile"):
        prepare(dataset, info, refs, 42)


def test_resize_prompt_derive_drop_and_terminal(example):
    dataset = example["datasets"][0]
    dataset["output"].update(terminal_action="zero", action_semantics="velocity")
    dataset["transforms"] = [
        {"name": "resize", "params": {"width": 32, "height": 32}},
        {"name": "color_space", "params": {"target": "BGR"}},
        {"name": "prompt", "params": {"mode": "mapping", "target_language": "en", "mapping": {"拿起方块": "Pick up the block"}}},
        {"name": "derive", "params": {"function": "norm", "inputs": ["observation.state"], "output": "state_norm", "shape": [1], "dtype": "float32"}},
    ]
    summary = run(example)
    root = Path(summary["output_dir"]) / "demo/dataset"
    info = json_read(root / "meta/info.json")
    assert info["features"]["observation.images.front"]["shape"] == [32, 32, 3]
    assert jsonl_read(root / "meta/tasks.jsonl")[0]["task"] == "Pick up the block"
    for meta in jsonl_read(root / "meta/episodes.jsonl"):
        table = pq.read_table(safe_path(root, info["data_path"], meta["episode_index"], 1000))
        assert table["action"].to_pylist()[-1] == [0, 0]
        assert np.asarray(table["state_norm"].to_pylist()).ravel() == pytest.approx(np.linalg.norm(table["observation.state"].to_pylist(), axis=1))
    validate_output(root, info)


def test_shared_physical_parquet(example):
    dataset = example["datasets"][0]
    info, refs, _ = inspect_dataset(dataset)
    tables = [read_episode(ref) for ref in refs]
    info["data_path"] = "data/shared.parquet"
    pq.write_table(pa.concat_tables(tables), Path(dataset["input"]) / "data/shared.parquet")
    from data_clean.io import json_write
    json_write(Path(dataset["input"]) / "meta/info.json", info)
    _, shared_refs, _ = inspect_dataset(dataset)
    assert len(read_episode(shared_refs[1])) == 40
    assert run(example)["datasets"]["demo"]["retained_frames"] == 52


def test_cli_check_run_and_exit_codes(example, tmp_path):
    config = tmp_path / "job.yaml"; config.write_text(yaml.safe_dump(example))
    command = [sys.executable, "-m", "data_clean"]
    assert subprocess.run(command + ["check", str(config)], capture_output=True).returncode == 0
    result = subprocess.run(command + ["run", str(config), "--dry-run", "--quiet"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert subprocess.run(command + ["run", str(config)], capture_output=True).returncode == 2
    assert subprocess.run(command + ["report", example["run"]["output_dir"]], capture_output=True).returncode == 0


def test_many_extreme_rules_share_scan(example):
    rule(example, "extreme", {"signal": "joint", "min_samples": 10}, "drop_invalid_frames")
    second = deepcopy(example["datasets"][0]["rules"][0]); second["id"] = "other_bounds"
    example["datasets"][0]["rules"].append(second)
    dataset = example["datasets"][0]
    info, refs, _ = inspect_dataset(dataset)
    stats, metrics = prepare(dataset, info, refs, 42)
    assert metrics["statistics_reads"] == 3
    assert stats["extreme"] == stats["other_bounds"]


def test_null_timestamps_drop_structurally(example):
    info, refs, _ = inspect_dataset(example["datasets"][0])
    table = read_episode(refs[0]); values = table["timestamp"].to_pylist(); values[4] = None
    table = table.set_column(table.column_names.index("timestamp"), "timestamp", pa.array(values, type=pa.float32()))
    pq.write_table(table, refs[0].path)
    summary = run(example)
    assert rows(summary["output_dir"])[0]["status"] == "dropped"
    assert summary["datasets"]["demo"]["failed_episodes"] == 0


def test_service_shares_execution_and_location(example):
    import time
    from data_clean.service import TaskService
    service = TaskService(max_tasks=1)
    try:
        task_id = service.submit(example)
        deadline = time.monotonic() + 20
        while service.status(task_id)["status"] in {"queued", "running"} and time.monotonic() < deadline:
            time.sleep(0.05)
        status = service.status(task_id)
        assert status["status"] == "success", status
        assert len(service.episodes(task_id, "demo")) == 3
        mapping = service.locate(task_id, "demo", 0, 0)
        assert mapping[0]["source_frame"] == 7
    finally:
        service.close()


def test_intrinsics_resize(example):
    from data_clean.io import json_write
    dataset = example["datasets"][0]
    info, refs, _ = inspect_dataset(dataset)
    info["features"]["camera.K"] = {"dtype": "float32", "shape": [3, 3], "names": None}
    json_write(Path(dataset["input"]) / "meta/info.json", info)
    for ref in refs:
        table = read_episode(ref)
        matrix = [[40, 0, 32], [0, 40, 24], [0, 0, 1]]
        table = table.append_column("camera.K", pa.array([matrix] * len(table), type=pa.list_(pa.list_(pa.float32(), 3), 3)))
        pq.write_table(table, ref.path)
    dataset["transforms"] = [{"name": "resize", "params": {"width": 32, "height": 32, "intrinsics": {"observation.images.front": "camera.K"}}}]
    summary = run(example)
    root = Path(summary["output_dir"]) / "demo/dataset"
    table = pq.read_table(root / "data/chunk-000/episode_000000.parquet")
    assert np.asarray(table["camera.K"].to_pylist())[0] == pytest.approx(np.array([[20, 0, 16], [0, 20, 16], [0, 0, 1]]))


def test_output_difference_does_not_bridge_gaps(example):
    dataset = example["datasets"][0]
    dataset["transforms"] = [{"name": "derive", "params": {"function": "difference", "inputs": ["observation.state"], "output": "state.diff", "shape": [2], "dtype": "float32"}}]
    summary = run(example)
    root = Path(summary["output_dir"]) / "demo/dataset"
    info = json_read(root / "meta/info.json")
    for episode in jsonl_read(root / "meta/episodes.jsonl"):
        table = pq.read_table(safe_path(root, info["data_path"], episode["episode_index"], 1000))
        assert table["state.diff"][0].as_py() == [0, 0]


def test_rule_failure_is_distinct_from_not_run(example):
    dataset = example["datasets"][0]
    dataset["rules"] = [
        {"id": "spike", "name": "spike", "params": {"signal": "joint", "median_window": 51, "savgol_window": 51, "residual_threshold": 1, "second_threshold": 1, "third_threshold": 1}, "on_unable": "error"},
        {"id": "later", "name": "spike", "params": {"signal": "joint", "residual_threshold": 1, "second_threshold": 1, "third_threshold": 1}},
    ]
    summary = run(example)
    assert summary["status"] == "partial_failure"
    outcomes = {r["id"]: r["status"] for r in rows(summary["output_dir"])[0]["rules"]}
    assert outcomes["spike"] == "failed"
    assert outcomes["later"] == "not_run"


def test_numeric_only_dry_run_never_decodes(example):
    dataset = example["datasets"][0]
    dataset["rules"] = [{"id": "valid", "name": "required_fields"}]
    example["run"]["dry_run"] = True
    summary = run(example)
    assert summary["datasets"]["demo"]["source_decode_calls"] == 0


def test_drop_optional_field_is_uniform(example):
    from data_clean.io import json_write
    dataset = example["datasets"][0]
    info, refs, _ = inspect_dataset(dataset)
    info["features"]["bad.eef"] = {"dtype": "float32", "shape": [1], "names": None}
    json_write(Path(dataset["input"]) / "meta/info.json", info)
    for ref in refs:
        table = read_episode(ref)
        table = table.append_column("bad.eef", pa.array([[float('nan')]] * len(table), type=pa.list_(pa.float32(), 1)))
        pq.write_table(table, ref.path)
    dataset["output"]["drop_fields"] = ["bad.eef"]
    summary = run(example)
    info = json_read(Path(summary["output_dir"]) / "demo/dataset/meta/info.json")
    assert "bad.eef" not in info["features"]
    assert summary["datasets"]["demo"]["retained_frames"] == 52


def test_nonfinite_timestamp_mapping_is_safe(example):
    _, refs, _ = inspect_dataset(example["datasets"][0])
    table = read_episode(refs[0]); values = table["timestamp"].to_pylist(); values[16] = float('nan')
    table = table.set_column(table.column_names.index("timestamp"), "timestamp", pa.array(values, type=pa.float32()))
    pq.write_table(table, refs[0].path)
    summary = run(example)
    assert summary["status"] == "success"
    mapping = pq.read_table(Path(summary["output_dir"]) / "demo/source_map.parquet").to_pylist()
    assert not any(r["source_episode"] == 0 and r["source_frame"] in [16, 17] for r in mapping)


def test_eef_and_visual_motion_rules(example):
    example["datasets"][0]["schema"]["eef"] = {"field": "action", "dims": [0]}
    configured = rule(example, "eef_joint_consistency", {"joint_signal": "joint", "eef_signal": "eef"})
    context = context_for(example, np.sin(np.arange(50)), np.zeros(50))
    context.dataset["schema"]["eef"] = context.dataset["schema"]["action"]
    assert evaluate(context, configured).status == "hit"
    from data_clean.filters.video import VideoRule
    visual = {"id": "visual", "name": "visual_static", "params": {"signal": "joint", "max_abs_step": 0.001, "min_duration_s": 0.3, "max_mean_difference": 1, "aggregation": "any_required_camera", "min_valid_cameras": 1}, "on_hit": "drop_redundant_frames"}
    context = context_for(example, [0] * 8 + list(range(1, 9)) + [8] * 8 + list(range(9, 17)))
    video = VideoRule(context, visual, ["front"])
    for i in range(context.length):
        video.consume("front", i, {"mean_difference": 0})
    result = video.finish()
    assert result.status == "hit"
    assert result.redundant[20] and not result.redundant[10]


def test_angle_unwrap_recovers_after_invalid_frame(example):
    ctx = context_for(example, [3.1, -3.1, float('nan'), 3.1, -3.1])
    ctx.dataset["schema"]["joint"]["representation"] = "angle"
    values = ctx.signal("joint")[:, 0]
    assert np.isfinite(values[[0, 1, 3, 4]]).all()
    assert abs(values[1] - values[0]) < 0.1
    assert abs(values[4] - values[3]) < 0.1
