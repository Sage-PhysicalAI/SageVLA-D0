"""Scoped subset accounting inside one true mixed batch of four.

Keep the original batch observer body, counter validation, per-item audits,
ordering checks and error publication. Only its trajectory-subset cardinality
changes: 1..4, not the old standalone true-batch 4/8 contract. The caller
validates the complete mixed batch as exactly four; pure M1 never calls here.
No global monkeypatch and no mutation of the immutable trajectory module.
"""

import types
import trajectory_input as trajectory
from batch_progress import merge


def assign_subset_progress(item_deltas, collate_delta):
    if not 1 <= len(item_deltas) <= 4:
        raise ValueError("trajectory subset must contain one to four items")
    return [
        dict(row, batch_collate_attributed=False)
        if i < len(item_deltas) - 1
        else dict(merge(row, collate_delta), batch_collate_attributed=True)
        for i, row in enumerate(item_deltas)
    ]


namespace = dict(trajectory.batch_observed_collate.__globals__)
namespace["assign_batch_progress"] = assign_subset_progress
trajectory_collate = types.FunctionType(
    trajectory.batch_observed_collate.__code__, namespace, "mixed_trajectory_collate"
)
