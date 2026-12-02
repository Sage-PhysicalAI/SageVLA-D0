from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EpisodeRef:
    dataset_id: str
    episode_index: int
    path: Path
    length: int
    tasks: tuple[str, ...] = ()
    data_from_index: int | None = None
    data_to_index: int | None = None
    videos: dict[str, dict] = field(default_factory=dict)
    task_index_remap: dict[int, int] = field(default_factory=dict)


@dataclass
class RuleResult:
    rule_id: str
    status: str = "passed"  # passed | hit | unable | not_run | failed
    reason: str | None = None
    drop_episode: bool = False
    invalid: np.ndarray | None = None
    redundant: np.ndarray | None = None
    protect: np.ndarray | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def summary(self):
        result = {"id": self.rule_id, "status": self.status, "reason": self.reason,
                  "drop_episode": self.drop_episode, "metrics": self.metrics}
        for name in ("invalid", "redundant", "protect"):
            mask = getattr(self, name)
            result[name + "_frames"] = int(np.count_nonzero(mask)) if mask is not None else 0
        return result


@dataclass
class EpisodeResult:
    dataset_id: str
    source_episode: int
    status: str
    input_frames: int
    segments: list[tuple[int, int]] = field(default_factory=list)  # half-open original row ranges
    rules: list[dict] = field(default_factory=list)
    temp_dir: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    error: dict | None = None


def contiguous_ranges(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(mask, dtype=bool), False]))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def merge_results(results: list[RuleResult], length: int, min_frames: int):
    invalid, redundant, protect = (np.zeros(length, dtype=bool) for _ in range(3))
    for result in results:
        for name, target in (("invalid", invalid), ("redundant", redundant), ("protect", protect)):
            value = getattr(result, name)
            if value is not None:
                if value.shape != (length,):
                    raise ValueError(f"{result.rule_id}: {name} mask has incorrect shape {value.shape}")
                target |= value
    keep = ~invalid & (~redundant | protect)
    if any(r.drop_episode for r in results):
        keep[:] = False
    segments = [(a, b) for a, b in contiguous_ranges(keep) if b - a >= min_frames]
    retained = np.zeros(length, dtype=bool)
    for a, b in segments:
        retained[a:b] = True
    return segments, {"invalid_frames": int(invalid.sum()), "redundant_frames": int(redundant.sum()),
                      "protected_frames": int(protect.sum()), "removed_frames": int((~retained).sum())}
