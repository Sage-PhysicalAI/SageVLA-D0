import math
import statistics
import time


def summarize(samples_ms):
    values = sorted(float(value) for value in samples_ms)
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("latencies must contain finite positive measured samples")

    def percentile(q):
        position = (len(values) - 1) * q
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        return values[lower] + (values[upper] - values[lower]) * (position - lower)

    return {"count": len(values), "mean_ms": statistics.mean(values),
            "p50_ms": percentile(0.5), "p95_ms": percentile(0.95),
            "p99_ms": percentile(0.99), "min_ms": values[0], "max_ms": values[-1]}


def measure_wall(fn, *, warmups=3, samples=100, synchronize=None, accelerator=False):
    """Wall-clock duration includes synchronization; inputs/reset belong in fn's contract."""
    if type(samples) is not int or samples < 1 or type(warmups) is not int or warmups < 0:
        raise ValueError("samples must be positive and warmups nonnegative")
    if accelerator and synchronize is None:
        raise ValueError("accelerator timing requires an explicit synchronization callback")
    sync = synchronize if synchronize is not None else lambda: None
    for _ in range(warmups):
        fn()
    sync()
    values = []
    for _ in range(samples):
        sync()
        start = time.perf_counter()
        fn()
        sync()
        values.append((time.perf_counter() - start) * 1000)
    return {"samples_ms": values, "summary": summarize(values)}
