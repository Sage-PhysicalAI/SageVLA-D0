import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_clean import io
from data_clean.io_v3 import DATA_PATH, V3Writer
from data_clean.types import EpisodeRef


@pytest.mark.parametrize('published', [False, True])
def test_nested_image_row_groups_are_bounded_and_preserve_values(tmp_path, monkeypatch, published):
    monkeypatch.setattr(io, '_PARQUET_ROW_GROUP_BYTES', 4096)
    image_type = pa.struct([('bytes', pa.binary()), ('path', pa.string())])
    images = [{'bytes': bytes([i]) * size, 'path': None}
              for i, size in enumerate([50] * 40 + [3000] * 5 + [50] * 40)]
    nested = pa.list_(pa.list_(pa.float32(), 3), 2)
    table = pa.table({
        'index': pa.array(range(len(images)), type=pa.int64()),
        'depth': pa.chunked_array([pa.array(images[:42], type=image_type),
                                  pa.array(images[42:], type=image_type)]),
        'tactile': pa.array([[[float(i)] * 3] * 2 for i in range(len(images))], type=nested)})
    if published:
        writer = V3Writer(tmp_path, {'features': {'depth': {'dtype': 'image', 'shape': [1, 1, 1]}},
                                    'data_files_size_in_mb': 100, 'data_path': DATA_PATH, 'chunks_size': 1000})
        location = writer.write_data(table, 0, 0)
        writer.close()
        assert location['dataset_to_index'] == len(images)
        path = tmp_path / 'data/chunk-000/file-000.parquet'
    else:
        path = tmp_path / 'segment.parquet'
        io.write_parquet(table, path)
    file = pq.ParquetFile(path)
    assert file.num_row_groups > 1
    for i in range(file.num_row_groups):
        assert file.read_row_group(i).nbytes <= io._PARQUET_ROW_GROUP_BYTES
    assert pq.read_table(path).equals(table)


def test_large_nested_shard_reads_groups_separately_and_slices_episode(tmp_path, monkeypatch):
    image_type = pa.struct([('bytes', pa.binary()), ('path', pa.string())])
    table = pa.table({
        'index': range(12), 'episode_index': [0] * 3 + [1] * 6 + [2] * 3,
        'depth': pa.array([{'bytes': bytes([i]) * 32, 'path': None} for i in range(12)],
                          type=image_type)})
    path = tmp_path / 'nested.parquet'
    pq.write_table(table, path, row_group_size=2)
    original = pq.ParquetFile
    read_groups = []

    class BoundedReader:
        def __init__(self, path):
            self.file = original(path)

        def __getattr__(self, name):
            return getattr(self.file, name)

        def read_row_groups(self, *args, **kwargs):
            raise pa.ArrowNotImplementedError('Nested data conversions not implemented for chunked array outputs')

        def read_row_group(self, group, **kwargs):
            read_groups.append(group)
            return self.file.read_row_group(group, **kwargs)

    monkeypatch.setattr(io, '_SHARD_CACHE_BYTES', 1)
    monkeypatch.setattr(pq, 'ParquetFile', BoundedReader)
    ref = EpisodeRef('task', 1, path, 6, (), 3, 9, {})
    assert io.read_episode(ref).equals(table.slice(3, 6))
    assert read_groups == [1, 2, 3, 4]
