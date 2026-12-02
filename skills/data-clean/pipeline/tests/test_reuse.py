from copy import deepcopy
from pathlib import Path
import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from data_clean.config import load_config
from data_clean.context import EpisodeContext
from data_clean.demo import create_demo
from data_clean.engine import run
from data_clean.filters import evaluate
from data_clean.io import inspect_dataset, json_write, read_episode
from data_clean.io_v3 import episode_metadata
from data_clean.reuse import execute, reuse
from data_clean.types import EpisodeRef
from data_clean.validation import validate_dataset


def prepare(tmp_path, zero_all=False):
    config = load_config(create_demo(tmp_path / 'demo', video=True))
    raw = Path(config['datasets'][0]['input'])
    path = next((raw / 'data').rglob('*.parquet'))
    table = pq.read_table(path)
    values = np.zeros((len(table), 2), dtype=np.float32)
    if not zero_all:
        values[80:] = [.2, 0]
    table = table.append_column('chassis.twist', pa.array(values.tolist(), type=pa.list_(pa.float32(), 2)))
    table = table.append_column('source_frame_id', table['frame_index'])
    pq.write_table(table, path)
    info = json.loads((raw / 'meta/info.json').read_text())
    info['features']['chassis.twist'] = {'dtype': 'float32', 'shape': [2], 'names': None}
    info['features']['source_frame_id'] = {'dtype': 'int64', 'shape': [1], 'names': None}
    json_write(raw / 'meta/info.json', info)
    config['datasets'][0]['id'] = 'task'
    config['datasets'][0]['output']['drop_fields'] = ['chassis.twist']
    config['datasets'][0]['output']['video_mode'] = 'copy_shards'
    run(config)
    previous = Path(config['run']['output_dir'])
    config['run']['output_dir'] = str(tmp_path / 'reused')
    config['datasets'][0]['output']['drop_fields'] = []
    config['datasets'][0]['schema']['twist'] = {'field': 'chassis.twist', 'dims': [0, 1]}
    config['datasets'][0]['rules'].append({'id': 'base_no_action', 'name': 'zero_episode_signal',
                                          'params': {'signal': 'twist'}, 'on_hit': 'drop_episode'})
    path = tmp_path / 'reuse.yaml'
    path.write_text(yaml.safe_dump(config))
    return {'config': str(path), 'previous_output': str(previous),
            'restore_fields': ['chassis.twist'], 'episode_rules': ['base_no_action']}


def test_reuse_restores_fields_preserves_gaps_stats_and_video_bytes(tmp_path, monkeypatch):
    entry = prepare(tmp_path)
    def forbidden(*args, **kwargs):
        raise AssertionError('Reuse must not decode or encode videos')
    monkeypatch.setattr('av.open', forbidden)
    result = reuse(entry)
    root = Path(result['summary']['output_dir']) / 'task/dataset'
    previous = Path(entry['previous_output']) / 'task/dataset'
    mapping = pq.read_table(root.parent / 'source_map.parquet')
    assert set(mapping['source_episode'].to_pylist()) == {2}
    old_map = pq.read_table(previous.parent / 'source_map.parquet')
    expected = old_map.filter(pa.compute.equal(old_map['source_episode'], 2))
    assert mapping['source_index'].to_pylist() == expected['source_index'].to_pylist()
    original_video = next((previous / 'videos').rglob('*.mp4'))
    new_video = next((root / 'videos').rglob('*.mp4'))
    assert hashlib.sha256(new_video.read_bytes()).digest() == hashlib.sha256(original_video.read_bytes()).digest()
    old_meta = {r['episode_index']: r for r in episode_metadata(previous)}
    new_meta = episode_metadata(root)
    for row in new_meta:
        frames = mapping.filter(pa.compute.equal(mapping['episode_index'], row['episode_index']))
        prior = next(r for r in old_meta.values() if r['dataset_from_index'] ==
                     expected['index'][expected['source_frame'].to_pylist().index(frames['source_frame'][0].as_py())].as_py())
        for key, value in row.items():
            if key.startswith('stats/observation.images.front/'):
                assert value == prior[key]
    assert validate_dataset(root)['status'] == 'passed'


def test_reuse_can_publish_empty_dataset(tmp_path):
    result = reuse(prepare(tmp_path, zero_all=True))
    assert result['summary']['datasets']['task']['retained_frames'] == 0
    root = Path(result['summary']['output_dir']) / 'task/dataset'
    assert json.loads((root / 'meta/info.json').read_text())['total_episodes'] == 0
    assert not list((root / 'videos').rglob('*.mp4'))


def test_reuse_filters_short_segments_and_records_original_ranges(tmp_path):
    entry = prepare(tmp_path)
    entry.update(restore_fields=[], episode_rules=[])
    config = load_config(entry['config'])
    previous = Path(entry['previous_output']) / 'task/dataset'
    rows = episode_metadata(previous)
    minimum = min(r['length'] for r in rows) + 1
    config['datasets'][0]['output']['min_segment_frames'] = minimum
    raw = Path(config['datasets'][0]['input'])
    relocated = raw.parent / 'HRDexDB__HRDexDB' / raw.name
    relocated.parent.mkdir()
    raw.rename(relocated)
    config['datasets'][0]['input'] = str(relocated)
    config['datasets'][0]['synchronization'] = {'mode': 'hrdex_source_frame_id',
        'frame_id_field': 'source_frame_id', 'frame_id_base': 0}
    Path(entry['config']).write_text(yaml.safe_dump(config))
    result = reuse(entry)
    root = Path(result['summary']['output_dir']) / 'task/dataset'
    old = pq.read_table(previous.parent / 'source_map.parquet')
    new = pq.read_table(root.parent / 'source_map.parquet')
    expected_ids = [r['episode_index'] for r in rows if r['length'] >= minimum]
    expected = old.filter(pa.compute.is_in(old['episode_index'], value_set=pa.array(expected_ids, type=pa.int64())))
    for field in ['source_episode', 'source_frame', 'source_index', 'source_timestamp']:
        assert new[field].to_pylist() == expected[field].to_pylist()
    assert all(r['length'] >= minimum for r in episode_metadata(root))
    dropped = [json.loads(line) for line in (root.parent / 'removed_short_segments.jsonl').read_text().splitlines()]
    assert len(dropped) == len(rows) - len(expected_ids)
    assert result['summary']['datasets']['task']['removed_short_frames'] == sum(r['length'] for r in dropped)
    assert any(r['kind'] == 'short_segment' for r in pq.read_table(root.parent / 'frame_reasons.parquet').to_pylist())


def test_reuse_rejects_lower_minimum_that_requires_restoring_frames(tmp_path):
    entry = prepare(tmp_path)
    config = load_config(entry['config'])
    config['datasets'][0]['output']['min_segment_frames'] = 1
    Path(entry['config']).write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match='cannot restore segments'):
        reuse(entry)


def test_reuse_applies_duration_gate_and_retimes_previous_clean_video(tmp_path):
    entry=prepare(tmp_path)
    entry.update(restore_fields=[],episode_rules=[])
    cfg=load_config(entry['config']);ds=cfg['datasets'][0]
    ds['output'].update(timebase_fps=5,min_segment_duration_s=2)
    Path(entry['config']).write_text(yaml.safe_dump(cfg))
    previous=Path(entry['previous_output'])/'task/dataset'
    clean={**ds,'input':str(previous),'rules':[],'schema':{},'transforms':[]}
    old_info,old_refs,_=inspect_dataset(clean)
    retained=[r for r in old_refs if r.length>=10]
    result=reuse(entry)
    root=Path(result['summary']['output_dir'])/'task/dataset'
    info,new_refs,_=inspect_dataset({**clean,'input':str(root)})
    assert info['fps']==5
    assert [r.length for r in new_refs]==[r.length for r in retained]
    for old,new in zip(retained,new_refs):
        assert np.allclose(read_episode(new)['timestamp'].to_numpy(),np.arange(new.length)/5)
        assert new.videos['observation.images.front']['start']==old.videos['observation.images.front']['start']*2
    assert result['summary']['datasets']['task']['min_segment_frames']==10
    assert validate_dataset(root)['status']=='passed'
    import av
    with av.open(new_refs[0].videos['observation.images.front']['path']) as c:
        assert float(c.streams.video[0].average_rate)==5


@pytest.mark.parametrize('output_rate', [None, 5])
def test_segment_rule_excludes_only_fully_static_segment(tmp_path, monkeypatch, output_rate):
    entry = prepare(tmp_path)
    entry.update(restore_fields=[], episode_rules=[], segment_rules=['bounded'])
    cfg = load_config(entry['config'])
    cfg['datasets'][0]['output']['timebase_fps'] = output_rate
    cfg['datasets'][0]['rules'].append({'id':'bounded','name':'bounded_boundary_static',
        'params':{'signal':'twist','max_abs_step':0.001,'max_span':0.001},'on_hit':'report'})
    Path(entry['config']).write_text(yaml.safe_dump(cfg))
    from data_clean.types import RuleResult
    def check(context, rule):
        assert context.info['fps'] == 10
        assert np.diff(context.timestamps) == pytest.approx(0.1)
        # Episode 0 has a fully static span. Episode 1 only has a static prefix.
        runs = [{'start':0,'stop':context.length if context.ref.episode_index==0 else 2}]
        return RuleResult('bounded','hit',metrics={'runs':runs})
    monkeypatch.setattr('data_clean.reuse.evaluate', check)
    result = reuse(entry)
    root=Path(result['summary']['output_dir'])/'task/dataset'
    prior=pq.read_table(Path(entry['previous_output'])/'task/source_map.parquet')
    new=pq.read_table(root.parent/'source_map.parquet')
    expected=prior.filter(pa.compute.not_equal(prior['episode_index'],0))
    assert new['source_index'].to_pylist()==expected['source_index'].to_pylist()
    assert result['summary']['datasets']['task']['removed_static_segments']==1
    assert len((root.parent/'removed_static_segments.jsonl').read_text().splitlines())==1


def test_reuse_resume_requires_same_entry_and_existing_output(tmp_path):
    entry = prepare(tmp_path, zero_all=True)
    entry['sha256'] = hashlib.sha256(Path(entry['config']).read_bytes()).hexdigest()
    result = execute(entry)
    assert execute(entry) == result
    changed = {**entry, 'previous_output': str(tmp_path / 'different_previous')}
    with pytest.raises(ValueError, match='does not match'):
        execute(changed)
    Path(result['summary']['output_dir']).rename(tmp_path / 'relocated')
    with pytest.raises(ValueError, match='output is missing'):
        execute(entry)


def test_zero_episode_signal_preserves_partial_stationary_intervals():
    cfg = load_config({'version': 1, 'run': {'output_dir': '/tmp/zero-output'}, 'datasets': [{
        'id': 'task', 'input': '/tmp/zero-source', 'schema': {'twist': {'field': 'action', 'dims': [0]}},
        'rules': [{'id': 'zero', 'name': 'zero_episode_signal', 'params': {'signal': 'twist'}}]}]})
    ds = cfg['datasets'][0]
    for values, status in [([0, 0, 0], 'hit'), ([0, .1, 0], 'passed'), ([0, float('nan'), 0], 'unable')]:
        ctx = EpisodeContext(EpisodeRef('task', 0, Path('unused'), len(values)),
                             pa.table({'action': [[v] for v in values]}), ds, {'fps': 30})
        assert evaluate(ctx, ds['rules'][0]).status == status
