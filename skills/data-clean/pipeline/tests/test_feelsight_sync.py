from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import pytest

from data_clean.config import load_config, ConfigError
from data_clean.demo import create_demo
from data_clean.engine import run
from data_clean.io import inspect_dataset, read_episode, replace_column


def fixture(tmp_path):
    config = load_config(create_demo(tmp_path/'fixture', video=True))
    ds = config['datasets'][0]
    old = Path(ds['input'])
    target = tmp_path/'Feelsight/Feelsight_real_v1'
    target.parent.mkdir(parents=True)
    old.rename(target)
    ds['input'] = str(target)
    ds.update(id='task', rules=[], transforms=[], episodes=[0])
    ds['synchronization'] = {'mode': 'feelsight_frame_index', 'frame_id_field': 'frame_index', 'frame_id_base': 0}
    ds['output']['video_mode'] = 'reencode'
    _, refs, _ = inspect_dataset(ds)
    ref = refs[0]
    video = ref.videos['observation.images.front']['path']
    with av.open(video) as c:
        images = [f.to_ndarray(format='rgb24') for f in c.decode(video=0)][:ref.length]
    with av.open(video, 'w') as c:
        stream = c.add_stream('libx264', rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, 'yuv420p'
        for image in images:
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format='rgb24')):
                c.mux(packet)
        for packet in stream.encode():
            c.mux(packet)
    table = read_episode(ref)
    recorded = np.arange(ref.length)*.1 + np.sin(np.arange(ref.length))*.025
    table = replace_column(table, 'timestamp', recorded)
    pq.write_table(table, ref.path)
    config['run']['output_dir'] = str(tmp_path/'output')
    return config, recorded


def test_recorded_jitter_does_not_remove_synchronized_images(tmp_path):
    cfg, recorded = fixture(tmp_path)
    counts = run(cfg)['datasets']['task']
    assert counts['retained_frames'] == 40 and counts['failed_episodes'] == 0
    root = Path(cfg['run']['output_dir'])/'task/dataset'
    mapping = pq.read_table(root.parent/'source_map.parquet')
    assert np.allclose(mapping['source_timestamp'], recorded)
    ds = {**cfg['datasets'][0], 'input': str(root)}
    _, refs, _ = inspect_dataset(ds)
    with av.open(refs[0].videos['observation.images.front']['path']) as c:
        images = list(c.decode(video=0))
    assert len(images) == 40
    assert np.allclose([f.time for f in images], np.arange(40)/10)


def test_mismatched_source_video_length_is_rejected(tmp_path):
    cfg, _ = fixture(tmp_path)
    _, refs, _ = inspect_dataset(cfg['datasets'][0])
    video = refs[0].videos['observation.images.front']['path']
    with av.open(video, 'w') as c:
        stream = c.add_stream('libx264', rate=10)
        stream.width, stream.height, stream.pix_fmt = 32, 24, 'yuv420p'
        for _ in range(39):
            for p in stream.encode(av.VideoFrame.from_ndarray(np.full((24,32,3),80,np.uint8), format='rgb24')):
                c.mux(p)
        for p in stream.encode():
            c.mux(p)
    assert run(cfg)['datasets']['task']['retained_frames'] == 0


def test_feelsight_mapping_requires_explicit_real_source_and_reencode(tmp_path):
    cfg, _ = fixture(tmp_path)
    cfg['datasets'][0]['output']['video_mode'] = 'copy_shards'
    with pytest.raises(ConfigError, match='per-episode'):
        load_config(cfg)
    cfg['datasets'][0]['input'] = str(tmp_path/'Feelsight/Feelsight_sim_occlusion_v1')
    with pytest.raises(ConfigError, match='restricted'):
        load_config(cfg)
