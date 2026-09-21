from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator, Iterable, Iterator
from dataclasses import dataclass, field

from ..contracts import AsyncBinaryRuntime, BinaryRuntime
from ..core.response import JevResponse
from ..core.types import State
from ..inference.compilation.plan import QuestionPlan
from .pipeline import EvaluationPipeline


@dataclass(frozen=True, slots=True, kw_only=True)
class BoundEvaluator:
    """A validated rule snapshot borrowing a synchronous runtime."""

    _runtime: BinaryRuntime = field(repr=False)
    _pipeline: EvaluationPipeline = field(repr=False)
    _plan: QuestionPlan = field(repr=False)
    model: str

    def evaluate(self, *, state: State) -> JevResponse:
        prepared = self._pipeline.prepare(plan=self._plan, model=self.model, state=state)
        output = self._runtime.score(model=prepared.model, prompts=prepared.prompts)
        return self._pipeline.finish(prepared, output)

    def iter_evaluate(self, states: Iterable[State]) -> Iterator[JevResponse]:
        """Consume states lazily in order, stopping on the first error."""
        if isinstance(states, (str, bytes, bytearray)):
            raise ValueError("states must be an iterable of state values, not a string")
        for state in states:
            yield self.evaluate(state=state)


@dataclass(frozen=True, slots=True, kw_only=True)
class AsyncBoundEvaluator:
    """A validated rule snapshot borrowing a native asynchronous runtime."""

    _runtime: AsyncBinaryRuntime = field(repr=False)
    _pipeline: EvaluationPipeline = field(repr=False)
    _plan: QuestionPlan = field(repr=False)
    model: str

    async def evaluate(self, *, state: State) -> JevResponse:
        prepared = self._pipeline.prepare(plan=self._plan, model=self.model, state=state)
        output = await self._runtime.score(model=prepared.model, prompts=prepared.prompts)
        return self._pipeline.finish(prepared, output)

    async def iter_evaluate(
        self, states: Iterable[State] | AsyncIterable[State],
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
