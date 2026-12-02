import json
from pathlib import Path
import threading
from urllib.request import Request, urlopen

import pytest
import pyarrow.parquet as pq

from data_clean.config import load_config
from data_clean.demo import create_demo
from data_clean.engine import run
from data_clean.visualization.integration import CleaningStore, create_server
from data_clean.visualization.review_server import task_map


@pytest.fixture
def cleaned(tmp_path):
    config = load_config(create_demo(tmp_path / "demo", video=True, lerobot_version="v2.1"))
    return run(config), config


def test_v3_task_index_displays_instruction(tmp_path):
    from data_clean.io_v3 import write_tasks
    write_tasks(tmp_path, [{'task_index': 0, 'task': '把按钮放入盒子'}])
    assert task_map(tmp_path)[0] == '把按钮放入盒子'


def test_migrated_viewer_v21_video_and_report(cleaned, tmp_path):
    summary, config = cleaned
    store = CleaningStore(transcode_dir=tmp_path / "cache")
    payload = store.open_report(summary["output_dir"])
    assert payload["validation"]["ok"]
    assert len(payload["episodes"]) == 4
    for episode in payload["episodes"]:
        video = episode["videos"]["observation.images.front"]
        assert video["start"] == 0
        assert video["end"] == pytest.approx(episode["length"] / 10)
        assert episode["data_path"].endswith(f"episode_{episode['episode_index']:06d}.parquet")
    data = store.episode_data(payload["session"], 1)
    assert data["samples"][0]["source_episode"] == 0
    assert data["samples"][0]["source_frame"] == 17
    assert data["cleaning"]["record"]["status"] == "kept"
    source = store.open_report(summary["output_dir"], view="source")
    assert source["episodes"][1]["cleaning_status"] == "dropped"
    data = store.episode_data(source["session"], 0)
    black = next(s for s in data["samples"] if s["frame"] == 16)
    assert {"rule_id": "black", "kind": "invalid"} in black["cleaning_reasons"]
    dropped = store.episode_data(source["session"], 1)
    assert dropped["cleaning"]["record"]["status"] == "dropped"


def test_dry_run_review_falls_back_to_original(cleaned, tmp_path):
    _, config = cleaned
    config["run"].update(dry_run=True, output_dir=str(tmp_path / "dry_run"))
    summary = run(config)
    store = CleaningStore(transcode_dir=tmp_path / "cache")
    payload = store.open_report(summary["output_dir"])
    assert payload["cleaning"]["view"] == "source"
    assert len(payload["episodes"]) == 3
    assert store.episode_data(payload["session"], 1)["cleaning"]["record"]["status"] == "dropped"


def test_http_review_report_range_and_task_endpoints(cleaned, tmp_path):
    summary, config = cleaned
    server = create_server(port=0, cache_dir=tmp_path / "cache")
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    def request(path, body=None, headers=None):
        req = Request(base + path, data=json.dumps(body).encode() if body is not None else None, headers=headers or {})
        return urlopen(req, timeout=20)
    try:
        with request("/") as response:
            html = response.read().decode()
            assert 'submit-job' in html and 'renderCleaningDetails' in html
        with request("/api/report/open", {"path": summary["output_dir"]}) as response:
            payload = json.load(response)
        with request(f"/api/episode?session={payload['session']}&episode=1") as response:
            assert json.load(response)["samples"][0]["source_frame"] == 17
        video = payload["episodes"][1]["videos"]["observation.images.front"]
        with request(f"/media/{payload['session']}/{video['media_id']}", headers={"Range": "bytes=0-15"}) as response:
            assert response.status == 206
            assert response.headers["Content-Length"] == "16"
            assert len(response.read()) == 16
        config["run"].update(output_dir=str(tmp_path / "submitted"), dry_run=True)
        with request("/tasks", {"config": config}) as response:
            assert response.status == 202
            task_id = json.load(response)["task_id"]
        with request(f"/tasks/{task_id}") as response:
            assert json.load(response)["status"] in {"queued", "running", "success"}
    finally:
        server.shutdown(); server.server_close(); server.tasks.close(); thread.join(timeout=5)


def test_viewer_roots_enforced(cleaned, tmp_path):
    summary, config = cleaned
    store = CleaningStore(allowed_roots=[Path(summary["output_dir"])], transcode_dir=tmp_path / "cache")
    assert store.open_report(summary["output_dir"])["cleaning"]["view"] == "output"
    with pytest.raises(ValueError, match="范围"):
        store.open_report(summary["output_dir"], view="source")


def test_original_nonfinite_signals_are_reviewable(cleaned, tmp_path):
    summary, _ = cleaned
    store = CleaningStore(transcode_dir=tmp_path / "cache")
    payload = store.open_report(summary["output_dir"], view="source")
    data = store.episode_data(payload["session"], 2)
    sample = next(row for row in data["samples"] if row["frame"] == 28)
    assert "observation.state[0]" not in sample["values"]
    assert any(reason["kind"] == "invalid" for reason in sample["cleaning_reasons"])
