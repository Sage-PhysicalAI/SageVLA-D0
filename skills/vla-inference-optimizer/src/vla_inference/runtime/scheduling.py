def partition_shares(partitions_ms, model_ms, *, overlaps=False):
    """Shares describe a recorded run; overlapping durations are not additive."""
    import math

    if not math.isfinite(model_ms) or model_ms <= 0:
        raise ValueError("model duration must be finite and positive")
    if any(not math.isfinite(value) or value < 0 for value in partitions_ms.values()):
        raise ValueError("partition durations must be finite and nonnegative")
    return {"overlapping": overlaps,
            "shares": {name: value / model_ms for name, value in partitions_ms.items()}}
