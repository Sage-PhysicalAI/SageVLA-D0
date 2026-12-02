from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_clean.config import load_config, ConfigError
from data_clean.engine import run
from data_clean.io import json_write, json_read, jsonl_read
from data_clean.io_v3 import episode_metadata, shard_path, write_tasks


def fixture(tmp_path):
    root = tmp_path / 'HRDexDB__HRDexDB' / 'allegro_v5'
    metadata = []
    offset = 0
    features = {'observation.arm_joint_state': {'dtype': 'float32', 'shape': [2]},
                'source_frame_id': {'dtype': 'int64', 'shape': [1]},
                'observation.images.front': {'dtype': 'video', 'shape': [16, 16, 3]}}
    for ep in range(4):
        ids = np.arange(1, 13)
        if ep == 0:
            ids = np.delete(ids, 2)
        n = len(ids)
        dim = 1 if ep == 3 else 2
        arm = np.zeros((n, dim), dtype=np.float32) if ep == 2 else np.full((n, dim), 0.5, dtype=np.float32)
        table = pa.table({'observation.arm_joint_state': pa.FixedSizeListArray.from_arrays(pa.array(arm.ravel()), dim),
                          'source_frame_id': ids, 'timestamp': (np.arange(n)*0.03).astype(np.float32),
                          'frame_index': np.arange(n), 'episode_index': np.full(n, ep),
                          'index': np.arange(offset, offset+n), 'task_index': np.zeros(n, dtype=np.int64)})
        path = root / f'data/chunk-000/file-{ep:03d}.parquet'
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        path = root / f'videos/observation.images.front/chunk-000/file-{ep:03d}.mp4'
        path.parent.mkdir(parents=True, exist_ok=True)
        frames = 11 if ep == 1 else 12
        with av.open(str(path), 'w') as c:
            stream = c.add_stream('libx264', rate=30)
            stream.width, stream.height, stream.pix_fmt = 16, 16, 'yuv420p'
            for i in range(frames):
                image = np.full((16, 16, 3), 50+i*10, dtype=np.uint8)
                for packet in stream.encode(av.VideoFrame.from_ndarray(image, format='rgb24')):
                    c.mux(packet)
            for packet in stream.encode():
                c.mux(packet)
        prefix = 'videos/observation.images.front/'
        metadata.append({'episode_index': ep, 'length': n, 'tasks': ['Manipulate object.'],
                         'data/chunk_index': 0, 'data/file_index': ep,
                         'dataset_from_index': offset, 'dataset_to_index': offset+n,
                         prefix+'chunk_index': 0, prefix+'file_index': ep,
                         prefix+'from_timestamp': 0., prefix+'to_timestamp': (n-1)/30})
        offset += n
    path = root / 'meta/episodes/chunk-000/file-000.parquet'
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(metadata), path)
    write_tasks(root, [{'task_index': 0, 'task': 'Manipulate object.'}])
    json_write(root/'meta/info.json', {'codebase_version': 'v3.0', 'fps': 30., 'chunks_size': 1000,
                                     'total_episodes': 4, 'total_frames': offset, 'features': features,
                                     'data_path': 'data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet',
                                     'video_path': 'videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4'})
    return {'version': 1, 'run': {'output_dir': str(tmp_path/'clean')},
            'datasets': [{'id': 'task', 'input': str(root), 'required_fields': ['observation.arm_joint_state'],
                          'schema': {}, 'rules': [], 'output': {'video_mode': 'copy_shards'},
                          'synchronization': {'mode': 'hrdex_source_frame_id', 'frame_id_field': 'source_frame_id', 'frame_id_base': 1}}]}


def test_gaps_missing_last_frame_zero_arm_and_bad_schema(tmp_path):
    config = fixture(tmp_path)
    summary = run(config)
    counts = summary['datasets']['task']
    assert counts['failed_episodes'] == 0
    assert counts['kept_episodes'] == 2
    assert counts['retained_frames'] == 22
    root = Path(summary['output_dir'])/'task/dataset'
    records = jsonl_read(root.parent/'episodes.jsonl')
    assert records[0]['segments'] == [[0, 2], [2, 11]]
    assert records[1]['segments'] == [[0, 11]]
    assert records[2]['status'] == records[3]['status'] == 'dropped'
    mapping = pq.read_table(root.parent/'source_map.parquet').to_pylist()
    original_tables = {ep: pq.read_table(Path(config['datasets'][0]['input'])/f'data/chunk-000/file-{ep:03d}.parquet') for ep in [0, 1]}
    info = json_read(root/'meta/info.json')
    for ep in episode_metadata(root):
        prefix = 'videos/observation.images.front/'
        copied = shard_path(root, info['video_path'], ep[prefix+'chunk_index'], ep[prefix+'file_index'], 'observation.images.front')
        with av.open(str(copied)) as c:
            pixels = [f.to_ndarray(format='rgb24') for f in c.decode(video=0) if ep[prefix+'from_timestamp']-.001 <= f.time < ep[prefix+'to_timestamp']-.001]
        rows = [m for m in mapping if m['episode_index'] == ep['episode_index']]
        assert len(pixels) == len(rows)
        for image, m in zip(pixels, rows):
            source = original_tables[m['source_episode']]
            fid = source['source_frame_id'][m['source_frame']].as_py()
            assert abs(float(image.mean()) - (50+(fid-1)*10)) < 3
            assert m['source_timestamp'] == source['timestamp'][m['source_frame']].as_py()


def test_duration_gate_runs_after_source_frame_gaps(tmp_path):
    cfg=fixture(tmp_path)
    cfg['datasets'][0]['episodes']=[0]
    cfg['datasets'][0]['output']['min_segment_duration_s']=.2
    result=run(cfg)
    counts=result['datasets']['task']
    assert counts['retained_frames']==9
    assert counts['removed_short_segments']==1 and counts['removed_short_frames']==2
    reasons=pq.read_table(Path(result['output_dir'])/'task/frame_reasons.parquet').to_pylist()
    assert any(r['kind']=='short_segment' and r['start']==0 and r['stop']==2 for r in reasons)


def test_mapping_cannot_be_enabled_for_other_collections(tmp_path):
    config = fixture(tmp_path)
    config['datasets'][0]['input'] = str(tmp_path/'RoboMIND2')
    with pytest.raises(ConfigError, match='restricted'):
        load_config(config)


def test_unknown_unit_spikes_and_static_report_keep_valid_rows(tmp_path):
    config = fixture(tmp_path)
    dataset = config['datasets'][0]
    dataset['schema'] = {'arm': {'field': 'observation.arm_joint_state', 'dims': [0, 1]}}
    dataset['rules'] = [
        {'id': 'trim_report', 'name': 'boundary_static', 'on_hit': 'report',
         'params': {'signal': 'arm', 'max_abs_step': 0.001, 'min_duration_s': 0.01, 'keep_frames': 0}},
        {'id': 'spike_report', 'name': 'spike', 'on_hit': 'report',
         'params': {'signal': 'arm', 'residual_threshold': 0.1, 'second_threshold': 0.1,
                    'third_threshold': 0.1, 'median_window': 3, 'savgol_window': 5}},
    ]
    path = Path(dataset['input']) / 'data/chunk-000/file-000.parquet'
    table = pq.read_table(path)
    arm = np.asarray(table['observation.arm_joint_state'].to_pylist(), dtype=np.float32)
    arm[5] = 100
    column = pa.FixedSizeListArray.from_arrays(pa.array(arm.ravel()), 2)
    pq.write_table(table.set_column(table.schema.get_field_index('observation.arm_joint_state'),
                                    'observation.arm_joint_state', column), path)
    summary = run(config)
    assert summary['datasets']['task']['retained_frames'] == 22
    root = Path(summary['output_dir']) / 'task'
    first = jsonl_read(root / 'episodes.jsonl')[0]
    rules = {r['id']: r for r in first['rules']}
    assert rules['spike_report']['status'] == 'hit'
    assert rules['trim_report']['status'] == 'hit'
    for name in ['spike_report', 'trim_report']:
        assert rules[name]['invalid_frames'] == rules[name]['redundant_frames'] == 0
        assert not rules[name]['drop_episode']


def test_explicit_tail_policy_keeps_prefix_and_drops_backward_row(tmp_path):
    config = fixture(tmp_path)
    dataset = config['datasets'][0]
    root = Path(dataset['input'])
    renamed = root.with_name('inspire_f1')
    root.rename(renamed)
    dataset['input'] = str(renamed)
    dataset['synchronization'].update(missing_tail_policy='drop_frames', nonmonotonic_policy='drop_frames')
    path = renamed / 'data/chunk-000/file-000.parquet'
    table = pq.read_table(path)
    ids = table['source_frame_id'].to_numpy().copy()
    ids[3] = 3  # After ID 4: exclude this row without reordering state/action.
    pq.write_table(table.set_column(table.schema.get_field_index('source_frame_id'),
                                   'source_frame_id', pa.array(ids)), path)
    summary = run(config)
    assert summary['datasets']['task']['retained_frames'] == 21
    root = Path(summary['output_dir']) / 'task'
    records = jsonl_read(root / 'episodes.jsonl')
    assert records[1]['segments'] == [[0, 11]]
    mapping = pq.read_table(root / 'source_map.parquet').to_pylist()
    assert not any(r['source_episode'] == 0 and r['source_frame'] == 3 for r in mapping)
    assert not any(r['source_episode'] == 1 and r['source_frame'] == 11 for r in mapping)
    for episode in episode_metadata(root / 'dataset'):
        rows = [r for r in mapping if r['episode_index'] == episode['episode_index']]
        values = pq.read_table(renamed / f"data/chunk-000/file-{rows[0]['source_episode']:03d}.parquet")
        source_ids = [values['source_frame_id'][r['source_frame']].as_py() for r in rows]
        assert np.all(np.diff(source_ids) == 1)


def test_tail_only_static_does_not_remove_start_or_middle(tmp_path):
    config = fixture(tmp_path)
    dataset = config['datasets'][0]
    dataset['episodes'] = [0]
    dataset['schema'] = {'arm': {'field': 'observation.arm_joint_state', 'dims': [0, 1]}}
    dataset['rules'] = [{'id': 'end_static', 'name': 'boundary_static', 'on_hit': 'drop_redundant_frames',
                         'params': {'signal': 'arm', 'max_abs_step': 0.001, 'min_duration_s': 0.03,
                                    'keep_frames': 0, 'boundaries': 'end'}}]
    path = Path(dataset['input']) / 'data/chunk-000/file-000.parquet'
    table = pq.read_table(path)
    arm = np.array([[0.5, 0.5]] * len(table), dtype=np.float32)
    arm[3:7] = 0.7
    arm[7:] = 0.9
    column = pa.FixedSizeListArray.from_arrays(pa.array(arm.ravel()), 2)
    pq.write_table(table.set_column(table.schema.get_field_index('observation.arm_joint_state'),
                                    'observation.arm_joint_state', column), path)
    summary = run(config)
    mapping = pq.read_table(Path(summary['output_dir']) / 'task/source_map.parquet')
    assert mapping['source_frame'].to_pylist() == list(range(8))


def test_tail_policy_keeps_only_monotonic_in_range_prefix(tmp_path):
    config = fixture(tmp_path)
    dataset = config['datasets'][0]
    dataset['episodes'] = [0]
    dataset['synchronization'].update(missing_tail_policy='drop_frames', nonmonotonic_policy='drop_frames')
    path = Path(dataset['input']) / 'data/chunk-000/file-000.parquet'
    table = pq.read_table(path)
    ids = table['source_frame_id'].to_numpy().copy()
    ids[4] = 13
    ids[5:] = np.arange(14, 14 + len(ids) - 5)
    # The camera ends at ID 12. No later matching rows can undo this prefix.
    pq.write_table(table.set_column(table.schema.get_field_index('source_frame_id'),
                                   'source_frame_id', pa.array(ids)), path)
    summary = run(config)
    assert summary['datasets']['task']['failed_episodes'] == 0
    assert summary['datasets']['task']['retained_frames'] == 4
