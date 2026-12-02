from pathlib import Path
from copy import deepcopy
import threading
import json
from urllib.request import urlopen

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_clean.config import load_config
from data_clean.demo import create_demo
from data_clean.engine import run
from data_clean.io import inspect_dataset, read_episode, json_write, materialize_images, encoded_image
from data_clean.io_v3 import episode_metadata


@pytest.mark.parametrize('defect', ['black', 'corrupt', 'missing_path', 'wrong_shape'])
def test_embedded_rgb_bad_frame_is_removed_and_later_bytes_preserved(tmp_path, monkeypatch, defect):
    config = load_config(create_demo(tmp_path/'source', video=False))
    dataset = config['datasets'][0]
    dataset['schema']['images'] = {'color_space': 'RGB', 'pixel_range': [0, 255]}
    dataset['output']['min_segment_frames'] = 1
    dataset['output']['video_mode'] = 'copy_shards'
    info, refs, _ = inspect_dataset(dataset)
    camera = 'observation.images.embedded'
    wrist = 'observation.images.wrist'
    info['features'][camera] = {'dtype': 'image', 'shape': [48, 64, 3], 'names': None}
    info['features'][wrist] = dict(info['features'][camera])
    image = np.full((48, 64, 3), [30, 40, 220], np.uint8)
    _, encoded = cv2.imencode('.png', image)
    _, black = cv2.imencode('.png', np.zeros_like(image))
    _, wrong_shape = cv2.imencode('.png', image[:24])
    defective = {'black': {'bytes': black.tobytes(), 'path': None},
                 'corrupt': {'bytes': b'broken PNG', 'path': None},
                 'missing_path': {'bytes': None, 'path': 'images/missing.png'},
                 'wrong_shape': {'bytes': wrong_shape.tobytes(), 'path': None}}[defect]
    paths = set(r.path for r in refs)
    for path in paths:
        table = pq.read_table(path)
        state = np.asarray(table['observation.state'].to_pylist(), dtype=np.float32)
        state[~np.isfinite(state)] = 0
        table = table.set_column(table.column_names.index('observation.state'), 'observation.state', pa.array(state.tolist(), type=table['observation.state'].type))
        entries = [defective if int(row['frame_index']) == 10 else {'bytes': encoded.tobytes(), 'path': None} for row in table.select(['frame_index']).to_pylist()]
        table = table.append_column(camera, pa.array(entries))
        table = table.append_column(wrist, pa.array(entries))
        pq.write_table(table, path)
    json_write(Path(dataset['input'])/'meta/info.json', info)
    dataset['rules'] = [{'id': 'black', 'name': 'black_frame', 'params': {}, 'on_hit': 'drop_invalid_frames'}]
    dry_config = deepcopy(config)
    dry_config['run']['dry_run'] = True
    dry_config['run']['output_dir'] += '_check'
    dry = run(dry_config)
    assert dry['datasets']['demo']['retained_frames'] == info['total_frames'] - len(refs)
    assert dry['datasets']['demo']['source_decode_calls'] == 2 * len(refs)
    summary = run(config)
    assert summary['status'] == 'success'
    assert summary['datasets']['demo']['retained_frames'] == info['total_frames'] - len(refs)
    output = Path(summary['output_dir'])/'demo/dataset'
    frames = []
    for path in (output/'data').rglob('*.parquet'):
        frames.extend(pq.read_table(path, columns=[camera])[camera].to_pylist())
    assert all(row['bytes'] == encoded.tobytes() for row in frames)
    rows = episode_metadata(output)
    assert all(f'stats/{camera}/mean' in row for row in rows)
    assert len(rows) == 2 * len(refs)
    from data_clean.visualization.integration import create_server
    server = create_server(port=0, cache_dir=tmp_path/'cache')
    payload = server.store.open(str(output))
    assert payload['episodes'][0]['images'] == [camera, wrist]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/api/image?session={payload['session']}&episode=0&camera={camera}&frame=0"
        with urlopen(url, timeout=20) as response:
            assert response.headers['Content-Type'] == 'image/png'
            assert response.read() == encoded.tobytes()
        read_table = pq.read_table
        reads = []
        def counted_read(*args, **kwargs):
            reads.append(kwargs.get('columns'))
            return read_table(*args, **kwargs)
        monkeypatch.setattr(pq, 'read_table', counted_read)
        for selected_camera in [wrist, camera, wrist]:
            content, mime = server.store.image_frame(payload['session'], 0, selected_camera, 1)
            assert content == encoded.tobytes() and mime == 'image/png'
        assert len(reads) == 1  # Alternating cameras reuses both compressed blocks.
        assert server.store.image_cache_bytes <= server.store.image_cache_budget
    finally:
        server.shutdown()
        server.server_close()
        server.tasks.close()
        thread.join(timeout=5)


@pytest.mark.parametrize('defect', [None, 'corrupt', 'missing_path', 'wrong_shape'])
def test_moved_depth_paths_preserve_uint16_bytes_and_output_statistics(tmp_path, defect, monkeypatch):
    config = load_config(create_demo(tmp_path / 'source', video=False))
    dataset = config['datasets'][0]
    root = Path(dataset['input'])
    info, refs, _ = inspect_dataset(dataset)
    field = 'observation.depth.front'
    info['features'][field] = {'dtype': 'image', 'shape': [48, 64, 1], 'names': None}
    depth = np.arange(48 * 64, dtype=np.uint16).reshape(48, 64) + 1000
    _, encoded = cv2.imencode('.png', depth)
    directory = root / 'images' / field / 'episode_000000'
    directory.mkdir(parents=True)
    image_path = directory / 'frame_000000.png'
    image_path.write_bytes(encoded.tobytes())
    old_path = '/old/machine/dataset/images/' + field + '/episode_000000/frame_000000.png'
    value = {'bytes': None, 'path': old_path}
    _, wrong_shape = cv2.imencode('.png', depth[:24])
    defective = {'corrupt': {'bytes': b'broken PNG', 'path': None},
                 'missing_path': {'bytes': None, 'path': 'images/missing.png'},
                 'wrong_shape': {'bytes': wrong_shape.tobytes(), 'path': None}}
    assert encoded_image(value, root) == encoded.tobytes()
    with pytest.raises(ValueError, match='escapes dataset'):
        encoded_image({'path': '../outside.png'}, root)
    for path in {ref.path for ref in refs}:
        table = pq.read_table(path)
        state = np.asarray(table['observation.state'].to_pylist(), dtype=np.float32)
        state[~np.isfinite(state)] = 0
        table = table.set_column(table.column_names.index('observation.state'), 'observation.state', pa.array(state.tolist(), type=table['observation.state'].type))
        entries = [defective[defect] if defect and row == 10 else value for row in table['frame_index'].to_pylist()]
        table = table.append_column(field, pa.array(entries, type=pa.struct([('bytes', pa.binary()), ('path', pa.string())])))
        pq.write_table(table, path)
    json_write(root / 'meta/info.json', info)
    dataset['schema']['images'] = {'color_space': 'RGB', 'pixel_range': [0, 255]}
    dataset['rules'] = [{'id': 'depth_decode', 'name': 'decode_failure', 'on_hit': 'drop_invalid_frames', 'params': {}}]
    dataset['output']['min_segment_frames'] = 1
    dataset['output']['video_mode'] = 'copy_shards'
    dry_config = deepcopy(config)
    dry_config['run']['dry_run'] = True
    dry_config['run']['output_dir'] += '_check'
    dry = run(dry_config)
    original_decode = cv2.imdecode
    decodes = []
    def decode(*args, **kwargs):
        decodes.append(1)
        return original_decode(*args, **kwargs)
    monkeypatch.setattr(cv2, 'imdecode', decode)
    summary = run(config)
    assert summary['status'] == 'success'
    assert summary['datasets']['demo']['failed_episodes'] == 0
    assert summary['datasets']['demo']['retained_frames'] == dry['datasets']['demo']['retained_frames']
    assert len(decodes) == info['total_frames'] - (len(refs) if defect == 'missing_path' else 0)
    if defect:
        from data_clean.io import jsonl_read
        rows = jsonl_read(Path(summary['output_dir'])/'demo/episodes.jsonl')
        for row in rows:
            kept = {i for a, b in row['segments'] for i in range(a, b)}
            assert 10 not in kept and set(range(18, 40)) <= kept
            assert any(r['id'] == 'depth_decode' and r['invalid_frames'] == 1 for r in row['rules'])
    output = Path(summary['output_dir']) / 'demo/dataset'
    table = pq.read_table(next((output / 'data').rglob('*.parquet')), columns=[field])
    assert all(row['bytes'] == encoded.tobytes() and row['path'] is None for row in table[field].to_pylist())
    actual = cv2.imdecode(np.frombuffer(table[field][0].as_py()['bytes'], np.uint8), cv2.IMREAD_UNCHANGED)
    assert actual.dtype == np.uint16 and np.array_equal(actual, depth)
    stats = json.loads((output / 'meta/stats.json').read_text())[field]
    assert stats['count'] == [summary['datasets']['demo']['retained_frames']]
    assert stats['min'] == [[[float(depth.min())]]]
    assert stats['max'] == [[[float(depth.max())]]]
    assert stats['mean'][0][0][0] == pytest.approx(depth.mean())
    assert stats['std'][0][0][0] == pytest.approx(depth.std())
    assert pq.read_table(refs[0].path, columns=[field])[field][0].as_py()['path'] == old_path
    from data_clean.visualization.integration import CleaningStore
    store = CleaningStore(transcode_dir=tmp_path / 'cache')
    source = store.open(str(root))
    content, mime = store.image_frame(source['session'], 0, field, 0)
    assert content == encoded.tobytes() and mime == 'image/png'
