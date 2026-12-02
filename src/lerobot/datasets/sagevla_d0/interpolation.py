"""Gap-bounded resampling for native robot streams."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def interpolate_stream(
    times: np.ndarray,
    values: np.ndarray,
    queries: np.ndarray,
    *,
    max_gap: float,
    cutoff: float | None = None,
    max_hold: float = 0.0,
    pose: bool = False,
) -> np.ndarray:
    """Linear/SLERP interpolation; causal tail uses explicitly bounded last-value hold."""
    times = np.asarray(times, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    queries = np.asarray(queries, dtype=np.float64)
    if not np.isfinite(max_gap) or max_gap <= 0 or not np.isfinite(max_hold) or max_hold < 0:
        raise ValueError("Invalid gap/hold limit")
    if (
        times.ndim != 1
        or len(times) < 1
        or values.ndim != 2
        or len(times) != len(values)
        or not np.isfinite(times).all()
        or not np.isfinite(values).all()
        or not (np.diff(times) > 0).all()
        or not np.isfinite(queries).all()
    ):
        raise ValueError("Invalid signal stream")
    if cutoff is not None:
        if not np.isfinite(cutoff) or queries.max() > cutoff + 1e-9:
            raise ValueError("Historical queries exceed the decision cutoff")
        stop = np.searchsorted(times, cutoff, side="right")
        times, values = times[:stop], values[:stop]
    if not len(times) or queries.min() < times[0] - 1e-9:
        raise ValueError("Incomplete history")
    hold = queries > times[-1] + 1e-9
    if hold.any() and (cutoff is None or queries.max() - times[-1] > max_hold + 1e-9):
        raise ValueError("Incomplete future or stale historical stream")
    q = np.clip(queries, times[0], times[-1])
    right = np.searchsorted(times, q).clip(0, len(times) - 1)
    exact = np.isclose(times[right], q, atol=1e-9, rtol=0)
    left = np.where(exact, right, right - 1)
    if (np.diff(times[left.min() : right.max() + 1]) > max_gap).any():
        raise ValueError("Window crosses signal gap")
    dt = times[right] - times[left]
    weight = np.divide(q - times[left], dt, out=np.zeros_like(q), where=dt > 0)
    result = values[left] * (1 - weight[:, None]) + values[right] * weight[:, None]
    if pose:
        if values.shape[1] != 7 or (np.linalg.norm(values[:, 3:], axis=1) < 1e-8).any():
            raise ValueError("Invalid pose quaternion")
        rotations = Rotation.from_quat(values[:, [4, 5, 6, 3]])
        rotation = Slerp(times, rotations)(q) if len(times) > 1 else rotations[np.zeros(len(q), int)]
        quat = rotation.as_quat()[:, [3, 0, 1, 2]]
        result[:, 3:] = quat * np.where(quat[:, :1] < 0, -1.0, 1.0)
    return result
