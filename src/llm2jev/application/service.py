from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from ..contracts import AsyncBinaryRuntime, BinaryRuntime, ModelIdentity
from ..core.request import JevRequest, Question
from ..core.response import JevResponse
from ..inference.assembler import Normalizer
from ..inference.compilation.compiler import compile_questions
from ..inference.compilation.plan import QuestionPlan
from ..inference.normalization import normalize_l1
from ..inference.prompt import PromptRenderer
from .bound import AsyncBoundEvaluator, BoundEvaluator
from .pipeline import EvaluationPipeline, create_pipeline


RuntimeT = TypeVar("RuntimeT", BinaryRuntime, AsyncBinaryRuntime)


@dataclass(slots=True, kw_only=True)
class _EvaluationService(Generic[RuntimeT]):
    """One configuration and binding policy for both execution modes."""

    runtime: RuntimeT = field(repr=False)
    renderer: PromptRenderer | None = field(default=None, repr=False)
    normalizer: Normalizer = field(default=normalize_l1, repr=False)
    model_identity: ModelIdentity | None = None

    def __post_init__(self) -> None:
        self.renderer = self._pipeline().renderer

    def _pipeline(self) -> EvaluationPipeline:
        return create_pipeline(
            runtime=self.runtime, renderer=self.renderer,
            normalizer=self.normalizer, model_identity=self.model_identity,
        )

    def _binding(
        self, model: str, questions: Mapping[str, Question],
    ) -> tuple[EvaluationPipeline, QuestionPlan]:
        pipeline = self._pipeline()
        pipeline.validate_model(model)
        return pipeline, compile_questions(questions)


@dataclass(slots=True, kw_only=True)
class LLM2Jev(_EvaluationService[BinaryRuntime]):
    """Evaluate dynamic requests or bind reusable rules to a scoring runtime."""

    def bind(self, *, model: str, questions: Mapping[str, Question]) -> BoundEvaluator:
        pipeline, plan = self._binding(model, questions)
        return BoundEvaluator(
            _runtime=self.runtime, _pipeline=pipeline,
            _plan=plan, model=model,
        )

    def evaluate(self, request: JevRequest) -> JevResponse:
        return self.bind(model=request.model, questions=request.questions).evaluate(state=request.state)


@dataclass(slots=True, kw_only=True)
class AsyncLLM2Jev(_EvaluationService[AsyncBinaryRuntime]):
    """The native async entry point using the same compiler and pipeline."""

    def bind(self, *, model: str, questions: Mapping[str, Question]) -> AsyncBoundEvaluator:
        pipeline, plan = self._binding(model, questions)
        return AsyncBoundEvaluator(
            _runtime=self.runtime, _pipeline=pipeline,
            _plan=plan, model=model,
        )

    async def evaluate(self, request: JevRequest) -> JevResponse:
        return await self.bind(model=request.model, questions=request.questions).evaluate(state=request.state)
