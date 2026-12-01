"""Descriptors distinguish component semantics as well as matrix dimensions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class NumericalContract:
    """Optional exact-path requirements, separate from the mathematical operator."""

    accumulation: str
    rounding: str
    reduction: str = "none"
    mask: str = "none"
    rotary: str = "none"
    epsilon: float | None = None
    state: str = "none"

    def __post_init__(self):
        if not self.accumulation or not self.rounding:
            raise ValueError("accumulation and rounding contracts are required")
        if self.epsilon is not None and not 0 < self.epsilon < float("inf"):
            raise ValueError("epsilon must be finite and positive")


@dataclass(frozen=True)
class OperatorCase:
    operator: str
    component: str
    shape: tuple[int, ...]
    dtype: str
    layout: str = "contiguous"
    cache_role: str = "none"
    device: str = "cpu"
    numerics: NumericalContract | None = None
    architecture: str = "unspecified"
    compiler: str = "unspecified"
    strides: tuple[int, ...] = ()

    def __post_init__(self):
        if not self.operator or not self.component or not self.shape:
            raise ValueError("operator, component and concrete shape are required")
        if any(type(d) is not int or d < 0 for d in self.shape):
            raise ValueError("shape must contain nonnegative integer dimensions")
