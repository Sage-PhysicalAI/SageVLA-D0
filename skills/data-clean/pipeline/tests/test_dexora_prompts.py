from copy import deepcopy
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_clean.config import load_config
from data_clean.engine import run, validate_output_tables
from data_clean.io import inspect_dataset, json_write, jsonl_write, read_episode
from data_clean.io_v3 import episode_metadata, task_metadata, write_tasks


def dataset(tmp_path):
    root = tmp_path / 'Dexora/airbot_test'
    data = root / 'data/chunk-000/file-000.parquet'
    data.parent.mkdir(parents=True)
    table = pa.table({'observation.state': pa.array([[float(i)] for i in range(12)], type=pa.list_(pa.float32(), 1)),
                      'index': np.arange(12), 'episode_index': np.repeat(np.arange(3), 4),
                      'frame_index': np.tile(np.arange(4), 3), 'timestamp': np.tile(np.arange(4) / 20, 3),
                      'task_index': np.zeros(12, dtype=np.int64)})
    pq.write_table(table, data)
    meta = root / 'meta/episodes/chunk-000/file-000.parquet'
    meta.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([{'episode_index': i, 'length': 4, 'tasks': ['Wrong overwritten text.'],
                                        'data/chunk_index': 0, 'data/file_index': 0,
                                        'dataset_from_index': i * 4, 'dataset_to_index': (i + 1) * 4} for i in range(3)]), meta)
    write_tasks(root, [{'task_index': 0, 'task': 'source_action'}, {'task_index': 1, 'task': 'Wrong overwritten text.'}])
    jsonl_write(root / 'meta/episode_instruction_mapping.jsonl', [
        {'episode_index': 0, 'action_name': 'source_action', 'instruction': 'Turn the page.'},
        {'episode_index': 1, 'action_name': 'source_action', 'instruction': 'Turn the page.'},
        {'episode_index': 0, 'action_name': 'source_action', 'instruction': 'Sweep the table.'},
    ])
    json_write(root / 'meta/info.json', {'codebase_version': 'v3.0', 'fps': 20, 'chunks_size': 1000,
                                       'data_path': 'data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet',
                                       'total_episodes': 3, 'total_frames': 12, 'total_tasks': 2,
                                       'features': {'observation.state': {'dtype': 'float32', 'shape': [1]}}})
    return load_config({'version': 1, 'run': {'output_dir': str(tmp_path / 'output'), 'workers': 2},
                        'datasets': [{'id': 'task', 'input': str(root), 'rules': [], 'transforms': [],
                                      'required_fields': ['observation.state'], 'output': {'min_segment_frames': 1}}]})


def test_merged_local_ids_and_shared_task_id_get_correct_instructions(tmp_path):
    cfg = dataset(tmp_path)
    raw = Path(cfg['datasets'][0]['input'])
    before = {p: p.read_bytes() for p in raw.rglob('*') if p.is_file()}
    info, refs, tasks = inspect_dataset(cfg['datasets'][0])
    assert [tasks[read_episode(r)['task_index'][0].as_py()] for r in refs] == [
        'Turn the page.', 'Turn the page.', 'Sweep the table.']
    # Repeated cached reads must not change the shared raw shard.
    assert set(read_episode(refs[0])['task_index'].to_pylist()) == {0}
    result = run(cfg)
    assert result['status'] == 'success'
    clean = Path(result['output_dir']) / 'task/dataset'
    assert [e['tasks'] for e in episode_metadata(clean, False)] == [
        ['Turn the page.'], ['Turn the page.'], ['Sweep the table.']]
    assert [t['task'] for t in task_metadata(clean)] == ['Turn the page.', 'Sweep the table.']
    assert {p: p.read_bytes() for p in before} == before


def test_annotation_cannot_silently_bind_to_other_action(tmp_path):
    cfg = dataset(tmp_path)
    _, refs, _ = inspect_dataset(cfg['datasets'][0])
    p = refs[0].path
    t = pq.read_table(p)
    pq.write_table(t.set_column(t.column_names.index('task_index'), 'task_index', pa.array([99] * len(t))), p)
    with pytest.raises(ValueError, match='does not match stored action'):
        read_episode(refs[0])


def test_validation_rejects_episode_prompt_that_differs_from_frames(tmp_path):
    cfg = dataset(tmp_path)
    result = run(cfg)
    clean = Path(result['output_dir']) / 'task/dataset'
    info, _, _ = inspect_dataset({**deepcopy(cfg['datasets'][0]), 'input': str(clean)})
    p = next((clean / 'meta/episodes').rglob('*.parquet'))
    t = pq.read_table(p)
    pq.write_table(t.set_column(t.column_names.index('tasks'), 'tasks', pa.array([['Sweep the table.']] * len(t))), p)
    with pytest.raises(ValueError, match='instructions differ'):
        validate_output_tables(clean, info)


def test_source_validation_rejects_consistently_wrong_output_prompt(tmp_path):
    from data_clean.validation import validate_dataset
    cfg = dataset(tmp_path)
    result = run(cfg)
    clean = Path(result['output_dir']) / 'task/dataset'
    tasks = task_metadata(clean)
    tasks[0]['task'] = 'Wrong but internally consistent instruction.'
    write_tasks(clean, tasks)
    p = next((clean / 'meta/episodes').rglob('*.parquet'))
    t = pq.read_table(p)
    rows = t.to_pylist()
    for row in rows[:2]:
        row['tasks'] = [tasks[0]['task']]
    pq.write_table(pa.Table.from_pylist(rows, schema=t.schema), p)
    with pytest.raises(ValueError, match='mapped original instruction'):
        validate_dataset(clean)
