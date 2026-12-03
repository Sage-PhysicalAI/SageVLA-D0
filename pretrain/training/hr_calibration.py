"""Relocate only the manifest-bound HR calibration JSON to private GPFS.

No dataset enumeration, hash, source edits, geometry changes or guard bypass.
The frozen reader continues to verify numeric/media paths and camera values.
"""
from lerobot.datasets.pretraining_layout import asset_name, identifier

import copy
import os
import json
from pathlib import Path
import time
import types

ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = Path(os.environ["D0_HRDEX_ROOT"])
LIMIT = 65536


def stamp(path):
    s = Path(path).stat()
    return [s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def relative(path):
    rel = Path(path).relative_to(SOURCE_ROOT)
    if (
        len(rel.parts) != 5
        or rel.parts[0] != "human"
        or rel.parts[-2] != "cam_param"
        or rel.name not in ("extrinsics.json", "intrinsics.json")
        or ".." in rel.parts
    ):
        raise ValueError("exact HR calibration path required")
    return rel


def read_small(path):
    p = Path(path)
    before = stamp(p)
    if not 0 < before[0] <= LIMIT or p.is_symlink():
        raise ValueError("calibration size/symlink bound")
    data = p.read_bytes()
    if stamp(p) != before or len(data) != before[0]:
        raise ValueError("calibration changed during read")
    return data, before


def package(reader, destination):
    """One-shot manifest whitelist copy, checked by the original reader first."""
    destination = Path(destination)
    destination.mkdir(exist_ok=False)
    paths = sorted(p for p in reader.manifest["source_guards"] if "/cam_param/" in p)
    if len(paths) != 864 or len(reader.bindings) != 432:
        raise ValueError("frozen HR calibration population changed")
    records = {}
    total = 0
    for source in paths:
        rel = relative(source)
        reader._guard(Path(source))
        raw, original = read_small(source)
        value = json.loads(raw)
        if rel.name == "extrinsics.json":
            scene = str(rel.parent.parent)
            matches = [
                b for b in reader.bindings.values() if b["original_episode_id"] == scene
            ]
            if not matches or any(
                value[c["camera_id"]] != c["world_to_camera"]
                for b in matches
                for c in b["calibration"]["cameras"].values()
            ):
                raise ValueError("original camera binding differs")
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(raw)
        copied, observed = read_small(target)
        if copied != raw or stamp(source) != original:
            raise ValueError("copy differs or source changed")
        records[source] = dict(
            relative=str(rel),
            source_stat=original,
            relocated_stat=observed,
            full_json=value,
        )
        total += len(raw)
    result = dict(
        passed=True,
        version=identifier("hrdex-calibrated-frame"),
        time=time.time(),
        files=len(records),
        bytes=total,
        bindings=432,
        records=records,
        byte_comparison=True,
        hashes=False,
        source_writes=0,
    )
    with (destination / "MANIFEST.json").open("x") as f:
        json.dump(result, f, allow_nan=False)
    return result


def bind(reader, directory=Path(os.environ["D0_TRAIN_DATA_ROOT"]) / asset_name("calibration/hrdex")):
    directory = Path(directory)
    manifest = directory / "MANIFEST.json"
    if manifest.stat().st_size > 32 * 2**20:
        raise ValueError("calibration manifest bound")
    bundle = json.loads(manifest.read_text())
    if not bundle["passed"] or bundle["version"] != identifier("hrdex-calibrated-frame"):
        raise ValueError("calibration package identity")
    expected = {p for p in reader.manifest["source_guards"] if "/cam_param/" in p}
    if expected != set(bundle["records"]) or len(expected) != 864:
        raise ValueError("calibration coverage changed")
    original_guard = reader._guard
    mapped = {}
    updated = copy.deepcopy(reader.manifest)
    for source, record in bundle["records"].items():
        if record["relative"] != str(relative(source)):
            raise ValueError("calibration source path binding")
        target = directory / record["relative"]
        mapped[str(target)] = record
        del updated["source_guards"][source]
        updated["source_guards"][str(target)] = record["relocated_stat"]

    def guard(self, path):
        record = mapped.get(str(path))
        if record is None:
            return original_guard(path)
        raw, observed = read_small(path)
        if (
            observed != record["relocated_stat"]
            or json.loads(raw) != record["full_json"]
        ):
            raise ValueError("relocated calibration changed")

    reader.manifest = updated
    reader._guard = types.MethodType(guard, reader)
    # All calibration paths are checked at service startup, before any draw.
    for target in mapped:
        reader._guard(Path(target))
    return dict(
        files=len(mapped),
        bytes=bundle["bytes"],
        source_writes=0,
        calibration_values_changed=False,
        version=bundle["version"],
    )


if __name__ == "__main__":
    import os
    import sys

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    sys.path.insert(
        0,
        os.path.join(os.environ["D0_TRAIN_ADAPTER_ROOT"], asset_name("human_trajectory_reader")),
    )
    from importlib import import_module
    FutureReader = import_module(identifier("human_trajectory")).FutureReader

    r = package(FutureReader(), ROOT / "calibration")
    print(json.dumps({k: v for k, v in r.items() if k != "records"}))
