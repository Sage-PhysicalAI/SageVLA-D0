from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_clean.config import load_config
from data_clean.demo import create_demo
from data_clean.engine import run
from data_clean.io import json_read
from data_clean.validation import refresh, validate_dataset


@pytest.mark.parametrize('version', ['v3', 'v2.1'])
def test_source_validation_detects_modified_action_and_resumes(tmp_path, version, capsys):
    config = load_config(create_demo(tmp_path / 'demo', lerobot_version=version))
    summary = run(config)
    root = Path(summary['output_dir']) / 'demo/dataset'
    reports = tmp_path / 'reports'
    reports.mkdir()
    (reports / 'training_dataset_roots.txt').write_text(str(root) + '\n')
    assert refresh(reports)['passed'] == 1
    capsys.readouterr()
    assert refresh(reports)['passed'] == 1
    assert capsys.readouterr().out == ''
    table_path = sorted((root / 'data').rglob('*.parquet'))[0]
    table = pq.read_table(table_path)
    actions = table['action'].to_pylist()
    actions[0][0] += 10
    table = table.set_column(table.schema.get_field_index('action'), 'action',
                             pa.array(actions, type=table.schema.field('action').type))
    pq.write_table(table, table_path)
    assert refresh(reports)['failed'] == 1
    result = json_read(reports / 'output_validation.json')['datasets'][0]
    assert 'output action differs from source frame' in result['error']
    # A repaired output has a new signature and is checked again.
    actions[0][0] -= 10
    table = table.set_column(table.schema.get_field_index('action'), 'action',
                             pa.array(actions, type=table.schema.field('action').type))
    pq.write_table(table, table_path)
    assert refresh(reports)['passed'] == 1
    timestamps = table['timestamp'].to_pylist()
    timestamps[0] += 5
    table = table.set_column(table.schema.get_field_index('timestamp'), 'timestamp',
                             pa.array(timestamps, type=table.schema.field('timestamp').type))
    pq.write_table(table, table_path)
    assert refresh(reports)['failed'] == 1
    assert 'Output timestamp differs' in json_read(reports / 'output_validation.json')['datasets'][0]['error']


def test_source_validation_rejects_wrong_mapping_and_accepts_terminal_zero(tmp_path):
    config = load_config(create_demo(tmp_path / 'demo'))
    config['datasets'][0]['output'].update(terminal_action='zero', action_semantics='delta_target')
    summary = run(config)
    root = Path(summary['output_dir']) / 'demo/dataset'
    result = validate_dataset(root)
    assert result['samples'][-1]['terminal_zero_fields'] == ['action']
    path = root.parent / 'source_map.parquet'
    table = pq.read_table(path)
    indices = table['source_index'].to_pylist()
    indices[0] += 1
    table = table.set_column(table.schema.get_field_index('source_index'), 'source_index',
                             pa.array(indices, type=pa.int64()))
    pq.write_table(table, path)
    with pytest.raises(ValueError, match='Original global index differs'):
        validate_dataset(root)
