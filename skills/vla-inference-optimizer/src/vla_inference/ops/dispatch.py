"""Select only explicitly registered, applicable implementations."""

from dataclasses import dataclass
from typing import Callable

from .contracts import OperatorCase


@dataclass(frozen=True)
class Implementation:
    name: str
    backend: str
    operator: str
    supports: Callable[[OperatorCase], bool]
    run: Callable
    validation: str = "experimental"


class Registry:
    def __init__(self):
        self._implementations = {}

    def register(self, implementation: Implementation):
        key = (implementation.backend, implementation.name)
        if key in self._implementations:
            raise ValueError(f"duplicate implementation: {key}")
        self._implementations[key] = implementation

    def select(self, case: OperatorCase, *, backend: str, name: str) -> Implementation:
        implementation = self._implementations.get((backend, name))
        if implementation is None:
            raise LookupError(f"unregistered implementation: {backend}/{name}")
        if implementation.operator != case.operator or not implementation.supports(case):
            raise ValueError(f"implementation {backend}/{name} does not support {case}")
        return implementation
