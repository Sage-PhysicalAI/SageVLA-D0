from dataclasses import dataclass

from ..validation.reporting import GRAPH_CHANGES, STAGES


@dataclass(frozen=True)
class StagePlan:
    stage: str
    changes: tuple[str, ...]
    baseline_ref: str

    def __post_init__(self):
        if self.stage not in STAGES or not self.baseline_ref:
            raise ValueError("valid stage and frozen baseline reference are required")
        if self.stage == "b" and (not self.changes or set(self.changes) - GRAPH_CHANGES):
            raise ValueError("stage b permits graph adaptation plumbing only")
