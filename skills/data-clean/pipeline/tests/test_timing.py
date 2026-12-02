from copy import deepcopy
from pathlib import Path
import json

import av
import numpy as np
import pyarrow.parquet as pq
import pytest

from data_clean.config import load_config, ConfigError
from data_clean.demo import create_demo
from data_clean.engine import run
from data_clean.io import inspect_dataset, read_episode
from data_clean.io_v3 import episode_metadata
from data_clean.timing import minimum_segment_frames
from data_clean.timing import retime_video
import subprocess
import imageio_ffmpeg


def test_duration_threshold_uses_output_timebase():
    dataset={'output':{'min_segment_frames':1,'min_segment_duration_s':3,'timebase_fps':15}}
    assert minimum_segment_frames(dataset,30)==45
    dataset['output']['timebase_fps']=None
    assert minimum_segment_frames(dataset,30)==90
    dataset['output']['min_segment_frames']=100
    assert minimum_segment_frames(dataset,15)==100


def test_retimed_export_keeps_frames_and_video_packets(tmp_path):
    cfg=load_config(create_demo(tmp_path/'source',video=True))
    dataset=cfg['datasets'][0]
    dataset['rules']=[];dataset['transforms']=[]
    dataset['episodes']=[0,1]
    dataset['output'].update(video_mode='copy_shards',timebase_fps=5,min_segment_duration_s=3)
    cfg['run']['output_dir']=str(tmp_path/'output')
    original_info,original_refs,_=inspect_dataset(dataset)
    summary=run(cfg)
    assert summary['datasets']['demo']['retained_frames']==80
    root=tmp_path/'output/demo/dataset'
    info=json.loads((root/'meta/info.json').read_text());assert info['fps']==5
    clean=deepcopy(dataset);clean['input']=str(root)
    _,refs,_=inspect_dataset(clean)
    assert np.allclose(read_episode(refs[0])['timestamp'].to_numpy(),np.arange(40)/5)
    assert refs[1].videos['observation.images.front']['start']==8
    before=Path(original_refs[0].videos['observation.images.front']['path'])
    after=Path(refs[0].videos['observation.images.front']['path'])
    with av.open(str(before)) as a,av.open(str(after)) as b:
        left=[p for p in a.demux(a.streams.video[0]) if p.size]
        right=[p for p in b.demux(b.streams.video[0]) if p.size]
        assert len(left)==len(right)
        assert all(bytes(x)==bytes(y) for x,y in zip(left,right))
        assert all(abs(float(y.pts*y.time_base)-2*float(x.pts*x.time_base))<1e-6 for x,y in zip(left,right))
    mapping=pq.read_table(root.parent/'source_map.parquet')
    assert mapping['source_timestamp'][1].as_py()==pytest.approx(0.1)
    dataset['output']['min_segment_duration_s']=9
    cfg['run']['output_dir']=str(tmp_path/'empty')
    assert run(cfg)['datasets']['demo']['retained_frames']==0
    assert episode_metadata(tmp_path/'empty/demo/dataset')==[]
    counts=json.loads((tmp_path/'empty/summary.json').read_text())['datasets']['demo']
    assert counts['removed_short_segments']==2 and counts['removed_short_frames']==80
    reasons=pq.read_table(tmp_path/'empty/demo/frame_reasons.parquet').to_pylist()
    assert [(r['start'],r['stop']) for r in reasons if r['kind']=='short_segment']==[(0,40),(0,40)]


def test_invalid_timebase_rejected(tmp_path):
    cfg=load_config(create_demo(tmp_path/'source'))
    cfg['datasets'][0]['output']['timebase_fps']=0
    with pytest.raises(ConfigError,match='timebase_fps'):load_config(cfg)


@pytest.mark.parametrize('minimum,retained,removed', [(39,39,0), (40,0,39)])
def test_length_gate_checks_after_terminal_action_drop(tmp_path, minimum, retained, removed):
    cfg = load_config(create_demo(tmp_path/'source', video=False))
    dataset = cfg['datasets'][0]
    dataset.update(rules=[], transforms=[], episodes=[0])
    dataset['output'].update(terminal_action='drop_last', min_segment_frames=minimum)
    cfg['run']['output_dir'] = str(tmp_path/'output')
    counts = run(cfg)['datasets']['demo']
    assert counts['retained_frames'] == retained
    assert counts['removed_short_frames'] == removed
    assert counts['removed_short_segments'] == (1 if removed else 0)
    rows = episode_metadata(tmp_path/'output/demo/dataset')
    assert [r['length'] for r in rows] == ([39] if retained else [])


def test_retime_corrects_small_mux_rounding_and_packet_duration(tmp_path):
    ds=load_config(create_demo(tmp_path/'source',video=True))['datasets'][0]
    _,refs,_=inspect_dataset(ds)
    source=refs[0].videos['observation.images.front']['path']
    drift=tmp_path/'drift.mp4';target=tmp_path/'retimed.mp4'
    # A one-tick rounding defect reproduces the real Franka container issue.
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',source,'-map','0:v:0','-c','copy',
        '-bsf:v',r'setts=pts=PTS-if(gt(PTS\,20000)\,1\,0):dts=DTS-if(gt(DTS\,20000)\,1\,0)',str(drift)],check=True)
    proof=retime_video(drift,target,2,10)
    assert proof['packet_durations_corrected'] and proof['max_timestamp_rounding_correction_s']>0
    with av.open(str(target)) as c:
        stream=c.streams.video[0]
        assert float(stream.average_rate)==5
        for packet in c.demux(stream):
            if packet.size:
                assert float(packet.pts*packet.time_base)*5==pytest.approx(round(float(packet.pts*packet.time_base)*5))
