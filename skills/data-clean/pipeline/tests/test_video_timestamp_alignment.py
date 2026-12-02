from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from data_clean.config import load_config
from data_clean.demo import create_demo
from data_clean.engine import run
from data_clean.io import inspect_dataset
from data_clean.timing import align_video_timestamps


def jittered_video(tmp_path):
    base, source = tmp_path / 'base.mp4', tmp_path / 'jitter.mp4'
    with av.open(str(base), 'w') as output:
        stream = output.add_stream('libx264', rate=30)
        stream.width = stream.height = 32
        stream.pix_fmt = 'yuv420p'
        stream.options = {'bf': '0', 'threads': '1', 'preset': 'ultrafast'}
        for index in range(60):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), index * 3, np.uint8), format='rgb24')
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    with av.open(str(base)) as old, av.open(str(source), 'w') as new:
        a = old.streams.video[0]
        b = new.add_stream_from_template(a)
        b.time_base = Fraction(1, 16000)
        for packet in old.demux(a):
            if not packet.size:
                continue
            index = round(float(packet.pts * packet.time_base) * 30)
            origin = 0 if index < 30 else 16154
            packet.pts = packet.dts = origin + round((index % 30) / 30 * 1000) * 16
            packet.duration, packet.time_base, packet.stream = 528, Fraction(1, 16000), b
            new.mux(packet)
    return source


def test_shared_video_alignment_preserves_payload_pixels_unused_frames_and_episode_phase(tmp_path):
    source = jittered_video(tmp_path)
    target = tmp_path / 'aligned.mp4'
    ranges = [(0, 30), (1.009625 + 5 / 30, 15)]
    proof = align_video_timestamps(source, target, 30, ranges)
    assert proof['video_encode_calls'] == 0
    assert proof['compressed_packets_verified'] == 60
    assert proof['retained_frames_verified'] == 45
    assert 0 < proof['max_timestamp_rounding_correction_s'] < .001
    with av.open(str(source)) as old, av.open(str(target)) as new:
        before, after = list(old.decode(old.streams.video[0])), list(new.decode(new.streams.video[0]))
        assert len(before) == len(after) == 60
        for index, (a, b) in enumerate(zip(before, after)):
            assert np.array_equal(a.to_ndarray(format='rgb24'), b.to_ndarray(format='rgb24'))
            if index < 30:
                assert b.time == pytest.approx(index / 30, abs=1e-5)
            elif 35 <= index < 50:
                assert b.time == pytest.approx(1.009625 + (index - 30) / 30, abs=1e-5)
            else:
                assert b.time == pytest.approx(a.time, abs=1e-6)


def test_alignment_rejects_missing_retained_frame(tmp_path):
    source = jittered_video(tmp_path)
    with pytest.raises(ValueError, match='missing source frames'):
        align_video_timestamps(source, tmp_path / 'bad.mp4', 30, [(0, 31)])


def test_copy_shards_alignment_handles_selected_episodes_and_keeps_source_mapping(tmp_path):
    config = load_config(create_demo(tmp_path / 'source', video=True))
    config['run'].update(output_dir=str(tmp_path / 'output'), workers=2, max_in_flight=4)
    dataset = config['datasets'][0]
    dataset.update(rules=[], transforms=[], episodes=[0, 1])
    dataset['output'].update(video_mode='copy_shards', align_video_timestamps=True)
    result = run(config)
    assert result['status'] == 'success'
    assert result['datasets']['demo']['retained_frames'] == 80
    assert result['datasets']['demo']['timing_s']['encode_s'] == 0
    output = dict(dataset, input=str(tmp_path / 'output/demo/dataset'))
    info, refs, _ = inspect_dataset(output)
    assert [ref.length for ref in refs] == [40, 40]
    assert refs[1].videos['observation.images.front']['start'] == 4
    assert (tmp_path / 'output/demo/video_timestamp_alignment.json').exists()
