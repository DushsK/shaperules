"""What a rule reads that is not in its arguments: the facts it was given, and the library it answers for.

A rule given `facts=` sets them here for the length of the call, and
`dims.at_least`, `at_most`, `can_be`, `equal`, `unequal` and `bounds` read
them. The answer still depends only on the rule's arguments: nothing is
left set once the rule returns.

`LIBRARY` is the library the rules answer for, NumPy unless a caller sets
another. A rule reads it once, at its top, with `current()`, and passes
what it needs to its helpers. The cases of an `Unknown` are written after
the rule has returned, so what writes them is given the library's
decisions when the rule makes it and never reads `LIBRARY` itself.
"""
from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING

from ._libraries import NUMPY, Library

if TYPE_CHECKING:
    from .facts import Facts

ACTIVE: ContextVar[Facts | None] = ContextVar("shaperules_facts", default=None)

LIBRARY: ContextVar[Library] = ContextVar("shaperules_library", default=NUMPY)

_LAYOUT_Z3_COST = 4
"""Work units charged per Z3 query attempted during layout case expansion (before cache lookup)."""

_WALK_LAYOUT_BUDGET = 3072
"""Total layout-case work units shared across all view steps of one `requires(..., no_copy=True)` walk."""

_ADAPTER_LAYOUT_BUDGET = 4096
"""Total layout-case work units shared across all view proofs of one `synthesize_adapter` call."""


class RanOut(Exception):
    """Raised by what writes a piece when its cases or work exceed the budget: the message is the reason."""


class LayoutBudget:
    """Deterministic work budget shared across layout case expansions in a walk or adapter search."""

    __slots__ = ("left", "parent", "reason")

    def __init__(self, limit: int, reason: str, parent: LayoutBudget | None = None) -> None:
        self.left = limit
        self.parent = parent
        self.reason = reason

    def exhausted(self) -> bool:
        return self.left < 0 or (self.parent is not None and self.parent.exhausted())

    def take(self, cost: int = 1) -> None:
        if self.parent is not None:
            self.parent.take(cost)
        self.left -= cost
        if self.left < 0:
            raise RanOut(self.reason)


LAYOUT_BUDGET: ContextVar[LayoutBudget | None] = ContextVar("shaperules_layout_budget", default=None)


def charge_layout(cost: int = 1) -> None:
    """Debit the active layout-case budget, if one is set, raising `RanOut` when it is spent."""
    budget = LAYOUT_BUDGET.get()
    if budget is not None:
        budget.take(cost)


def current() -> Library:
    """The library the rules answer for: NumPy unless a caller set another."""
    return LIBRARY.get()
