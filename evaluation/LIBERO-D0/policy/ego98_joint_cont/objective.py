"""Frozen action/video/FAST-CE weighting for the independent 1:1:1 run."""

WEIGHTS = (1.0, 1.0, 1.0)


def weighted_objective(action, video, fast_ce):
    return WEIGHTS[0] * action + WEIGHTS[1] * video + WEIGHTS[2] * fast_ce.mean()
