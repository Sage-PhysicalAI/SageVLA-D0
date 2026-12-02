import errno
import os
from pathlib import Path

import pytest

from data_clean.io_v3 import V3Writer, VIDEO_PATH, shard_path


@pytest.mark.parametrize("cross_filesystem", [False, True])
def test_unchanged_video_shards_preserve_payload_offsets_and_source(tmp_path, monkeypatch, cross_filesystem):
    source = tmp_path / "source.mp4"
    payload = b"immutable compressed video packets" * 100
    source.write_bytes(payload)
    before = source.stat()
    if cross_filesystem:
        def different_filesystem(*args):
            raise OSError(errno.EXDEV, "Different filesystem")
        monkeypatch.setattr(os, "link", different_filesystem)
    output = tmp_path / "output"
    writer = V3Writer(output, {"features": {}, "chunks_size": 1000, "video_path": VIDEO_PATH})
    first = writer.copy_video_source("front", str(source), 10.0, 12.0)
    second = writer.copy_video_source("front", str(source), 15.0, 16.0)
    target = shard_path(output, VIDEO_PATH, 0, 0, "front")
    assert source.read_bytes() == target.read_bytes() == payload
    assert source.stat().st_mtime_ns == before.st_mtime_ns
    assert first["videos/front/from_timestamp"] == 10.0
    assert second["videos/front/from_timestamp"] == 15.0
    assert first["videos/front/file_index"] == second["videos/front/file_index"] == 0
    assert len(list((output / "videos").rglob("*.mp4"))) == 1
