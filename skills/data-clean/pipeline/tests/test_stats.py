import numpy as np
import pyarrow as pa

from data_clean.io import StatsAccumulator, numeric_stats
from data_clean.io_v3 import V3Writer


def test_streamed_nested_statistics_match_full_population(tmp_path):
    values = np.arange(7 * 3 * 2, dtype=np.uint16).reshape(7, 3, 2)
    features = {'depth': {'dtype': 'uint16', 'shape': [3, 2]}}
    table = pa.table({'depth': pa.array(values.tolist(), type=pa.list_(pa.list_(pa.uint16())))})
    accumulator = StatsAccumulator()
    accumulator.update(numeric_stats(table.slice(0, 2), features))
    accumulator.update(numeric_stats(table.slice(2, 5), features))
    result = accumulator.result()['depth']
    assert result['count'] == [7]
    for key, expected in [('mean', values.mean(axis=0)), ('std', values.std(axis=0)),
                          ('min', values.min(axis=0)), ('max', values.max(axis=0))]:
        np.testing.assert_allclose(result[key], expected)
    info = {'features': {'depth': {'dtype': 'uint16', 'shape': [256, 256]}}, 'chunks_size': 1000}
    assert V3Writer(tmp_path, info).metadata_rows < 10
