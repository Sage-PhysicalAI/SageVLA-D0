from copy import deepcopy
from pathlib import Path
import json

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_clean.config import load_config, ConfigError
from data_clean.demo import create_demo
from data_clean.engine import run, preflight
from data_clean.io import inspect_dataset, read_episode, json_read, jsonl_read, json_write, validate_output
from data_clean.io_v3 import episode_metadata, task_metadata, shard_path
from data_clean.cli import generate_config
from data_clean.visualization.integration import CleaningStore


@pytest.fixture
def example(tmp_path):
    return load_config(create_demo(tmp_path / "demo", video=True))


def test_v3_is_default_and_explicit_version_required(example):
    del example["datasets"][0]["lerobot_version"]
    config, inputs = preflight(example)
    assert config["datasets"][0]["lerobot_version"] == "v3"
    assert inputs["demo"]["info"]["codebase_version"] == "v3.0"
    example["datasets"][0]["lerobot_version"] = "v2.1"
    with pytest.raises(ConfigError, match="configured v2.1"):
        preflight(example)
    example["datasets"][0]["lerobot_version"] = "v3.0"
    assert load_config(example)["datasets"][0]["lerobot_version"] == "v3"
    path = Path(example['datasets'][0]['input']) / 'meta/info.json'
    info = json.loads(path.read_text())
    del info['chunks_size']
    path.write_text(json.dumps(info))
    restored, refs, _ = inspect_dataset(example['datasets'][0])
    assert restored['chunks_size'] == 1000 and len(refs) == 3
    assert 'chunks_size' not in json.loads(path.read_text())
    info['chunks_size'] = 0
    path.write_text(json.dumps(info))
    with pytest.raises(ConfigError, match='chunks_size'):
        inspect_dataset(example['datasets'][0])


def test_shared_v3_shard_and_video_offsets(example, monkeypatch):
    info, refs, tasks = inspect_dataset(example["datasets"][0])
    assert refs[0].path == refs[1].path == refs[2].path
    assert [ref.videos["observation.images.front"]["start"] for ref in refs] == [0, 4, 8]
    assert tasks == {0: "拿起方块"}
    import data_clean.io as io
    for entry in io._PARQUET_CACHE.values():
        entry['file'].close()
    io._PARQUET_CACHE.clear()
    original_parquet_file = pq.ParquetFile
    footer_reads = []
    def parquet_file(*args, **kwargs):
        footer_reads.append(args[0])
        return original_parquet_file(*args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(pq, 'ParquetFile', parquet_file)
        for ref in refs:
            table = read_episode(ref)
            assert len(table) == 40
            assert set(table["episode_index"].to_pylist()) == {ref.episode_index}
            assert table["index"][0].as_py() == ref.episode_index * 40
    assert len(footer_reads) == 1
    summary = run(example)
    assert summary["status"] == "success"
    assert summary["datasets"]["demo"]["retained_frames"] == 52
    report = jsonl_read(Path(summary["output_dir"]) / "demo/episodes.jsonl")
    assert report[0]["segments"] == [[7, 16], [17, 34]]
    assert report[2]["segments"] == [[7, 28], [29, 34]]
    root = Path(summary["output_dir"]) / "demo/dataset"
    output_info = json_read(root / "meta/info.json")
    assert output_info["codebase_version"] == "v3.0"
    assert not (root / "meta/episodes.jsonl").exists()
    assert not (root / "meta/tasks.jsonl").exists()
    episodes = episode_metadata(root)
    assert len(episodes) == 4
    assert len({(r["data/chunk_index"], r["data/file_index"]) for r in episodes}) == 1
    assert [row["dataset_from_index"] for row in episodes] == [0, 9, 26, 47]
    assert all(row["stats/observation.state/count"] == [row["length"]] for row in episodes)
    assert task_metadata(root) == [{"task_index": 0, "task": "拿起方块"}]
    validate_output(root, output_info)
    output_config = deepcopy(example["datasets"][0]); output_config["input"] = str(root)
    info, refs, _ = inspect_dataset(output_config)
    assert len(refs) == 4
    assert read_episode(refs[1])["timestamp"][0].as_py() == 0


def test_v3_parallel_and_mixed_versions(example, tmp_path):
    v2 = load_config(create_demo(tmp_path / "v2", video=True, lerobot_version="v2.1"))["datasets"][0]
    v2["id"] = "legacy"
    example["datasets"].append(v2)
    expected = run(example)
    example["run"].update(workers=2, max_in_flight=2, output_dir=str(tmp_path / "parallel"))
    actual = run(example)
    for dsid in ["demo", "legacy"]:
        a = jsonl_read(Path(expected["output_dir"]) / dsid / "episodes.jsonl")
        b = jsonl_read(Path(actual["output_dir"]) / dsid / "episodes.jsonl")
        assert [(r["status"], r["segments"], r["rules"]) for r in a] == [(r["status"], r["segments"], r["rules"]) for r in b]
        assert pq.read_table(Path(expected["output_dir"]) / dsid / "source_map.parquet").equals(pq.read_table(Path(actual["output_dir"]) / dsid / "source_map.parquet"))
    assert json_read(Path(actual["output_dir"]) / "legacy/dataset/meta/info.json")["codebase_version"] == "v2.1"
    assert json_read(Path(actual["output_dir"]) / "demo/dataset/meta/info.json")["codebase_version"] == "v3.0"


def test_v3_init_and_viewer(example, tmp_path):
    path = generate_config(example["datasets"][0]["input"], tmp_path / "generated.yaml")
    assert load_config(path)["datasets"][0]["lerobot_version"] == "v3"
    summary = run(example)
    store = CleaningStore(transcode_dir=tmp_path / "cache")
    output = store.open_report(summary["output_dir"])
    assert output["validation"]["ok"]
    assert store.episode_data(output["session"], 1)["samples"][0]["source_frame"] == 17
    source = store.open_report(summary["output_dir"], view="source")
    assert source["episodes"][2]["videos"]["observation.images.front"]["start"] == 8
    data = store.episode_data(source["session"], 2)
    assert data["cleaning"]["record"]["status"] == "kept"
    assert any(s["frame"] == 28 and any(r["kind"] == "invalid" for r in s["cleaning_reasons"]) for s in data["samples"])


def test_v3_empty_and_dryrun(example, tmp_path):
    example["datasets"][0]["output"]["min_segment_frames"] = 100
    summary = run(example)
    root = Path(summary["output_dir"]) / "demo/dataset"
    assert episode_metadata(root) == []
    assert task_metadata(root) == []
    validate_output(root, json_read(root / "meta/info.json"))
    example["run"].update(dry_run=True, output_dir=str(tmp_path / "dry"))
    summary = run(example)
    assert not (Path(summary["output_dir"]) / "demo/dataset").exists()


def test_large_v3_shard_reads_episode_groups_and_invalidates_cache(tmp_path, monkeypatch):
    import data_clean.io as io
    from data_clean.types import EpisodeRef
    path = tmp_path / 'shared.parquet'
    table = pa.table({'index': np.arange(12), 'episode_index': np.repeat(np.arange(3), 4),
                      'value': np.arange(12, dtype=np.float32)})
    pq.write_table(table, path, row_group_size=4)
    # Exercise the bounded path without allocating a 512 MB test fixture.
    monkeypatch.setattr(io, '_SHARD_CACHE_BYTES', 1)
    groups = []
    original_groups = io._episode_row_groups
    def selected_groups(*args):
        selected = original_groups(*args)
        groups.append(selected)
        return selected
    monkeypatch.setattr(io, '_episode_row_groups', selected_groups)
    refs = [EpisodeRef('test', i, path, 4, (), i * 4, (i + 1) * 4) for i in range(3)]
    for ref in refs:
        result = read_episode(ref, ['value'])
        assert result['value'].to_pylist() == list(range(ref.data_from_index, ref.data_to_index))
    assert groups == [[0], [1], [2]]
    assert not io._SHARD_CACHE
    crossing = EpisodeRef('test', 0, path, 6, (), 2, 8)
    assert read_episode(crossing)['index'].to_pylist() == list(range(2, 8))
    assert groups[-1] == [0, 1]
    # Unknown stats can cause disjoint conservative reads around the requested
    # episode. Missing groups outside its interval are not source corruption.
    entry = next(iter(io._PARQUET_CACHE.values()))
    entry['ranges'][0] = None
    assert read_episode(refs[2])['value'].to_pylist() == [8, 9, 10, 11]
    assert groups[-1] == [0, 2]
    # A rewritten path must release the old footer and use the new values.
    changed = table.set_column(2, 'value', pa.array(np.arange(12, dtype=np.float32) + 100))
    pq.write_table(changed, path, row_group_size=4, write_statistics=False)
    assert read_episode(refs[1])['value'].to_pylist() == [104, 105, 106, 107]
    assert groups[-1] == [0, 1, 2]
    assert len(io._PARQUET_CACHE) == 1


def test_invalid_v3_global_boundaries_fail_preflight(example):
    root = Path(example["datasets"][0]["input"])
    path = root / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[1]["dataset_from_index"] += 1
    pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises(ConfigError, match="contiguous"):
        preflight(example)


def test_v3_shard_rollover_and_output_transforms(example):
    dataset = example["datasets"][0]
    root = Path(dataset["input"])
    info = json_read(root / "meta/info.json")
    info["data_files_size_in_mb"] = 0.001
    json_write(root / "meta/info.json", info)
    dataset["transforms"] = [
        {"name": "resize", "params": {"width": 32, "height": 32}},
        {"name": "prompt", "params": {"target_language": "en", "mode": "mapping", "mapping": {"拿起方块": "Pick up the block"}}},
        {"name": "derive", "params": {"function": "norm", "inputs": ["observation.state"], "output": "state_norm", "shape": [1], "dtype": "float32"}},
    ]
    summary = run(example)
    output_root = Path(summary["output_dir"]) / "demo/dataset"
    metadata = episode_metadata(output_root)
    assert len({row["data/file_index"] for row in metadata}) > 1
    assert task_metadata(output_root)[0]["task"] == "Pick up the block"
    output_info = json_read(output_root / "meta/info.json")
    validate_output(output_root, output_info)
    for row in metadata:
        assert "stats/state_norm/mean" in row
        assert np.shape(row["stats/observation.images.front/mean"]) == (3, 1, 1)


def test_v3_missing_camera_metadata_does_not_export_bad_video(example):
    root = Path(example["datasets"][0]["input"])
    path = root / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[0]["videos/observation.images.front/file_index"] = None
    pq.write_table(pa.Table.from_pylist(rows), path)
    summary = run(example)
    records = jsonl_read(Path(summary["output_dir"]) / "demo/episodes.jsonl")
    assert records[0]["status"] == "dropped"
    assert summary["status"] == "success"
def test_copy_shards_retains_pixels_and_video_offsets(tmp_path):
    from data_clean.demo import create_demo
    from data_clean.config import load_config
    from data_clean.engine import run
    from data_clean.io_v3 import episode_metadata, shard_path
    from pathlib import Path
    import hashlib
    import av
    import json
    config = load_config(create_demo(tmp_path / 'demo_copy', video=True))
    config['datasets'][0]['output']['video_mode'] = 'copy_shards'
    summary = run(config)
    root = Path(summary['output_dir']) / 'demo/dataset'
    info = json.loads((root / 'meta/info.json').read_text())
    episodes = episode_metadata(root)
    camera = 'observation.images.front'
    original = next((Path(config['datasets'][0]['input']) / 'videos').rglob('*.mp4'))
    for episode in episodes:
        prefix = f'videos/{camera}/'
        copied = shard_path(root, info['video_path'], episode[prefix+'chunk_index'], episode[prefix+'file_index'], camera)
        assert hashlib.sha256(copied.read_bytes()).digest() == hashlib.sha256(original.read_bytes()).digest()
        with av.open(str(copied)) as container:
            frames = [f for f in container.decode(video=0) if episode[prefix+'from_timestamp'] - .001 <= f.time < episode[prefix+'to_timestamp'] - .001]
        assert len(frames) == episode['length']
    assert any(e[f'videos/{camera}/from_timestamp'] > 0 for e in episodes)
    validate_output(root, info)
