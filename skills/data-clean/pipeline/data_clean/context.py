"""Read-only arrays and lazily cached, parameter-specific shared features."""
import numpy as np
import pyarrow as pa
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter


class EpisodeContext:
    def __init__(self, ref, table, dataset, info, statistics=None):
        self.ref, self.table, self.dataset, self.info = ref, table, dataset, info
        self.length = len(table)
        self.arrays, self.cache = {}, {}
        self.statistics = statistics or {}
        self.feature_computations = 0
        self.cameras = []
        try:
            self.timestamps = self.array("timestamp").reshape(-1) if "timestamp" in table.column_names else np.arange(self.length) / info["fps"]
        except (ValueError, TypeError):
            # The mandatory structure check reports malformed timestamps before any rule runs.
            self.timestamps = np.arange(self.length) / info["fps"]

        if dataset.get('synchronization'):
            from .synchronization import video_timestamps
            self.timestamps = video_timestamps(self)

    def array(self, field):
        if field not in self.arrays:
            column = self.table[field].combine_chunks()
            if column.null_count:
                raise ValueError(f"{field}: contains null values")
            try:
                from .io import column_numpy
                result = column_numpy(column)
            except ValueError as exc:
                raise ValueError(f"{field}: inconsistent row shape") from exc
            result.flags.writeable = False
            self.arrays[field] = result
        return self.arrays[field]

    def shared(self, key, compute):
        if key not in self.cache:
            value = compute()
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
            self.cache[key] = value
            self.feature_computations += 1
        return self.cache[key]

    def signal(self, name):
        spec = self.dataset["schema"][name]
        key = ("signal", spec["field"], tuple(spec["dims"]), spec["representation"])
        def compute():
            raw = self.array(spec["field"])
            raw = raw.reshape(self.length, -1)
            data = raw[:, spec["dims"]].astype(np.float64)
            if spec["representation"] == "angle":
                from .types import contiguous_ranges
                for dimension in range(data.shape[1]):
                    for a, b in contiguous_ranges(np.isfinite(data[:, dimension])):
                        data[a:b, dimension] = np.unwrap(data[a:b, dimension])
            return data
        return self.shared(key, compute)

    def steps(self, name):
        return self.shared(("steps", name), lambda: np.abs(np.diff(self.signal(name), axis=0)))

    def smooth(self, name, median_window, savgol_window, polyorder):
        key = ("smooth", name, median_window, savgol_window, polyorder)
        def compute():
            data = self.signal(name)
            if len(data) < max(median_window, savgol_window):
                raise ValueError("sequence is shorter than configured smoothing windows")
            if not np.isfinite(data).all():
                raise ValueError("smoothing signal contains nonfinite values")
            median = median_filter(data, size=(median_window, 1), mode="nearest")
            return savgol_filter(median, savgol_window, polyorder, axis=0, mode="interp")
        return self.shared(key, compute)

    def static_mask(self, signal, threshold, guard_signals=(), guard_threshold=0):
        key = ("static", signal, tuple(np.atleast_1d(threshold)), tuple(guard_signals), tuple(np.atleast_1d(guard_threshold)))
        def compute():
            static = np.ones(self.length, dtype=bool)
            steps = self.steps(signal)
            static[1:] = np.isfinite(steps).all(axis=1) & (steps <= np.asarray(threshold)).all(axis=1)
            for guard in guard_signals:
                steps = self.steps(guard)
                static[1:] &= np.isfinite(steps).all(axis=1) & (steps <= np.asarray(guard_threshold)).all(axis=1)
            if self.length > 1:
                static[0] = static[1]
            return static
        return self.shared(key, compute)
