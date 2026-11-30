import math


def compare_outputs(reference, candidate, *, atol, rtol):
    """Compare real arrays without broadcasting or narrowing tensor precision.

    Integer pairs use exact subtraction before error statistics are converted to
    FP64. Complex and extended-precision outputs require a separate comparator.
    """
    import numpy as np

    if not all(math.isfinite(v) and v >= 0 for v in (atol, rtol)):
        raise ValueError("tolerances must be finite and nonnegative")

    def as_array(value):
        if hasattr(value, "detach"):
            value = value.detach().cpu()
            if value.is_complex():
                raise ValueError('outputs must be real numeric arrays')
            # NumPy cannot consume bfloat16 directly. Widen floating tensors,
            # retaining FP64 differences and keeping integer tensors exact.
            value = value.double() if value.is_floating_point() else value
            value = value.numpy()
        value = np.asarray(value)
        if value.dtype.kind not in 'biuf' or (value.dtype.kind == 'f' and value.dtype.itemsize > 8):
            raise ValueError('outputs must be real numeric arrays of at most FP64 precision')
        return value

    expected, actual = as_array(reference), as_array(candidate)
    if expected.shape != actual.shape:
        raise ValueError(f"shape mismatch: {expected.shape} != {actual.shape}")
    if expected.size == 0:
        raise ValueError("empty outputs do not establish correctness")
    integer_pair = expected.dtype.kind in 'biu' and actual.dtype.kind in 'biu'
    if not integer_pair:
        for value in (expected, actual):
            if value.dtype.kind in 'biu' and any(abs(int(v)) > 2**53 for v in value.flat):
                raise ValueError('large integer outputs require an integer counterpart')
    finite = bool(np.isfinite(expected).all() and np.isfinite(actual).all())
    result = {"passed": False, "shape": list(expected.shape), "atol": atol, "rtol": rtol,
              "finite": finite, "max_abs": None, "mae": None, "max_rel": None}
    if finite:
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            error = (np.asarray(np.abs(actual.astype(object) - expected.astype(object)), dtype=np.float64)
                     if integer_pair else np.abs(actual.astype(np.float64) - expected.astype(np.float64)))
            magnitude = np.abs(expected.astype(np.float64))
            threshold = atol + rtol * magnitude
            relative = error / np.maximum(magnitude, 1e-12)
        if not (np.isfinite(error).all() and np.isfinite(threshold).all() and np.isfinite(relative).all()):
            result['reason'] = 'comparison_overflow'
            return result
        result.update(
            passed=bool(np.all(error <= threshold)),
            max_abs=float(error.max()), mae=float((error / error.size).sum()),
            max_rel=float(relative.max()),
        )
    return result
