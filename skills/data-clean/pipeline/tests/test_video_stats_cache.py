import os

import av
import numpy as np
import pytest

from data_clean.config import load_config
from data_clean.demo import create_demo
from data_clean.io import inspect_dataset
from data_clean.video import validate_video


def test_video_stats_cache_reuses_identical_link_and_rechecks_changed_interval_or_file(tmp_path, monkeypatch):
    cfg = load_config(create_demo(tmp_path/'demo', video=True))
    info, refs, _ = inspect_dataset(cfg['datasets'][0])
    ref = refs[0]
    camera, video = next(iter(ref.videos.items()))
    source = video['path']
    shape = info['features'][camera]['shape']
    cache = tmp_path/'cache'
    actual_open = av.open
    calls = []
    def tracked_open(*args, **kwargs):
        calls.append(args[0])
        return actual_open(*args, **kwargs)
    monkeypatch.setattr(av, 'open', tracked_open)
    expected, _ = validate_video(source, ref.length, info['fps'], shape, video['start'], video['stop'], cache)
    linked = tmp_path/'linked.mp4'
    os.link(source, linked)
    cached, _ = validate_video(linked, ref.length, float(info['fps']), shape, video['start'], video['stop'], cache)
    assert len(calls) == 1 and cached == expected
    n = ref.length-5
    stop = video['start']+n/info['fps']
    cropped, _ = validate_video(linked, n, info['fps'], shape, video['start'], stop, cache)
    fresh, _ = validate_video(linked, n, info['fps'], shape, video['start'], stop)
    assert len(calls) == 3 and cropped['count'] == [n]
    for key in ['min', 'max', 'mean', 'std']:
        assert np.array_equal(cropped[key], fresh[key])
    stat = linked.stat()
    os.utime(linked, ns=(stat.st_atime_ns, stat.st_mtime_ns+1))
    validate_video(linked, ref.length, info['fps'], shape, video['start'], video['stop'], cache)
    assert len(calls) == 4
    with pytest.raises(ValueError, match='length must be integral'):
        validate_video(linked, ref.length+.5, info['fps'], shape, video['start'], video['stop'], cache)
    with pytest.raises(ValueError, match='shape mismatch'):
        validate_video(linked, ref.length, info['fps'], [shape[0]+1, *shape[1:]], video['start'], video['stop'], cache)
