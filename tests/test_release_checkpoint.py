import json
import sys
from pathlib import Path

import tempfile
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "d0_runtime"))
from benchmark_checkpoint import load_checkpoint
from export_checkpoint import export_checkpoint


def check_export(case, tmp_path, pretrain):
    weight = torch.arange(6, dtype=torch.bfloat16)
    old = tmp_path / "checkpoint.pt"
    info = {"model": {"embedding": weight, "head": weight}, "optimizer": {"unused": 1},
            "step": 1234, "recipe": {"tokenize_state": pretrain}}
    if not pretrain:
        info.update(schema="joint", statistics={"arm": {"mean": [0.1]}})
    if pretrain:
        info["versions"] = {"base": "/example/models--InternRobotics--InternVLA-A1.5-base"}
    torch.save(info, old)
    package = tmp_path / "policy"
    stats_path = None
    expected_stats = info.get("statistics")
    if pretrain:
        with case.assertRaisesRegex(ValueError, "--stats"):
            export_checkpoint(old, package)
        assert not package.exists()
        expected_stats = {"HRhuman/allegro": {"action": {"mean": [0.1]}}}
        stats_path = tmp_path / "source_stats.json"
        stats_path.write_text(json.dumps(expected_stats))
    export_checkpoint(old, package, stats_path=stats_path)
    if pretrain:
        assert (package / "stats.json").read_bytes() == stats_path.read_bytes()
        assert json.loads((package / "config.json").read_text())["versions"]["base"] == "InternRobotics/InternVLA-A1.5-base"
    assert {f.name for f in package.iterdir()} == {"config.json", "stats.json", "model.safetensors"}
    assert "optimizer" not in json.loads((package / "config.json").read_text())
    for path in (old, tmp_path, package):
        loaded = load_checkpoint(path, info.get("schema"))
        assert loaded["step"] == 1234
        assert loaded.get("statistics") == (expected_stats if path == package else info.get("statistics"))
        assert loaded["model"].keys() == info["model"].keys()
        for name, value in loaded["model"].items():
            assert value.dtype == weight.dtype and torch.equal(value, info["model"][name])


class ReleaseCheckpointTest(unittest.TestCase):
    def test_export_and_load(self):
        for pretrain in (True, False):
            with self.subTest(pretrain=pretrain), tempfile.TemporaryDirectory() as directory:
                check_export(self, Path(directory), pretrain)


if __name__ == "__main__":
    unittest.main()
