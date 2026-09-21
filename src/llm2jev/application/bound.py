"""Execution handles for a captured rule plan and a borrowed scoring runtime. Each call
owns preparation and response projection, and iterators consume records lazily in source
order. Cancellation and failures propagate without closing a runtime that another
evaluator may still need.
"""
from __future__ import annotations

from typing import AsyncIterable, AsyncIterator, Iterable, Iterator, Union

from dataclasses import dataclass, field

from ..contracts import AsyncBinaryRuntime, BinaryRuntime
from ..core.response import JevResponse
from ..core.types import State, JSONValue
from ..inference.compilation.plan import DecisionPlan
from .pipeline import EvaluationPipeline


@dataclass(frozen=True, init=False)
class BoundEvaluator:
    """A validated rule snapshot borrowing a synchronous runtime."""

    _runtime: BinaryRuntime = field(repr=False)
    _pipeline: EvaluationPipeline = field(repr=False)
    _plan: DecisionPlan = field(repr=False)
    model: str

    # Retain the validated plan and borrowed collaborators without capturing any per-record input.
    def __init__(
        self,
        *,
        _runtime: BinaryRuntime,
        _pipeline: EvaluationPipeline,
        _plan: DecisionPlan,
        model: str,
    ) -> None:
        object.__setattr__(self, "_runtime", _runtime)
        object.__setattr__(self, "_pipeline", _pipeline)
        object.__setattr__(self, "_plan", _plan)
        object.__setattr__(self, "model", model)

    # Prepare an isolated record, score its ordered candidates, then project against that same
    # plan.
    def evaluate(self, *, state: State) -> JevResponse:
        prepared = self._pipeline.prepare(plan=self._plan, model=self.model, state=state)
        output = self._runtime.score(model=prepared.model, prompts=prepared.prompts)
        return self._pipeline.finish(prepared, output)

    # Pull one record at a time and stop on failure; reject strings that would otherwise stream
    # characters.
    def iter_evaluate(self, states: Iterable[State]) -> Iterator[JevResponse]:
        """Consume states lazily in order, stopping on the first error."""
        if isinstance(states, (str, bytes, bytearray)):
            raise ValueError("states must be an iterable of state values, not a string")
        for state in states:
            yield self.evaluate(state=state)


@dataclass(frozen=True, init=False)
class AsyncBoundEvaluator:
    """A validated rule snapshot borrowing a native asynchronous runtime."""

    _runtime: AsyncBinaryRuntime = field(repr=False)
    _pipeline: EvaluationPipeline = field(repr=False)
    _plan: DecisionPlan = field(repr=False)
    model: str

    # Store binding-time policy separately from the state snapshots created by later awaited
    # calls.
    def __init__(
        self,
        *,
        _runtime: AsyncBinaryRuntime,
        _pipeline: EvaluationPipeline,
        _plan: DecisionPlan,
        model: str,
    ) -> None:
        object.__setattr__(self, "_runtime", _runtime)
        object.__setattr__(self, "_pipeline", _pipeline)
        object.__setattr__(self, "_plan", _plan)
        object.__setattr__(self, "model", model)

    # Keep preparation immutable across the await boundary so caller edits cannot change response
    # assembly.
    async def evaluate(self, *, state: State) -> JevResponse:
        prepared = self._pipeline.prepare(plan=self._plan, model=self.model, state=state)
        output = await self._runtime.score(model=prepared.model, prompts=prepared.prompts)
        return self._pipeline.finish(prepared, output)

    # Consume either source protocol sequentially; no hidden buffering, retries, or parallel model
    # calls occur.
    async def iter_evaluate(
        self, states: Union[Iterable[State], AsyncIterable[State]],
    ) -> AsyncIterator[JevResponse]:
        """Consume a sync or async source sequentially without buffering it."""
        if isinstance(states, (str, bytes, bytearray)):
            raise ValueError("states must be an iterable of state values, not a string")
        if isinstance(states, AsyncIterable):
            async for state in states:
                yield await self.evaluate(state=state)
        else:
            for state in states:
                yield await self.evaluate(state=state)
