import numpy as np
import pyarrow as pa
import pytest

from data_clean.audit import array
from data_clean.io import column_numpy


def test_boolean_numeric_profile_and_nested_arrays():
    boolean = array(pa.chunked_array([[True, False, True]]))
    good = boolean.astype(np.float64)
    assert np.ptp(good, axis=0).tolist() == [1.0]
    nested = pa.array([[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]], type=pa.list_(pa.list_(pa.float32(), 2), 2))
    assert array(pa.chunked_array([nested])).tolist() == [[1., 2., 3., 4.], [5., 6., 7., 8.]]
    assert column_numpy(nested.slice(1, 1)).tolist() == [[[5., 6.], [7., 8.]]]
    variable = pa.array(nested.to_pylist(), type=pa.list_(pa.list_(pa.float32())))
    assert column_numpy(variable.slice(1, 1)).tolist() == [[[5., 6.], [7., 8.]]]
    assert column_numpy(variable).dtype == np.float32
    with pytest.raises(ValueError, match='inconsistent shape'):
        column_numpy(pa.array([[1., 2.], [3.]], type=pa.list_(pa.float32())))
