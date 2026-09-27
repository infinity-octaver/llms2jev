"""Configure decision evaluation and bind reusable definitions to scoring ports. Sync and
async entry points share validation and plan compilation, while their execution modes
remain explicit. Services borrow runtimes; changing service configuration affects future
bindings rather than existing evaluator snapshots.
"""
from __future__ import annotations

from typing import Mapping, Optional, Tuple, Union


from ..contracts import AsyncBinaryRuntime, BinaryRuntime, ModelIdentity
from ..core.request import JevRequest, Question
from ..core.response import JevResponse
from ..inference.distribution import DistributionPolicy, RelativeSupport
from ..inference.compilation.compiler import RuleCompiler
from ..inference.compilation.plan import DecisionPlan
from ..inference.encoding import ProbeEncoder
from .bound import AsyncBoundEvaluator, BoundEvaluator
from .pipeline import EvaluationPipeline, create_pipeline


class _EvaluationService:
    """One configuration and binding policy for both execution modes."""

    # Capture extension configuration and validate it before accepting bindings; runtime ownership
    # remains external.
    def __init__(
        self,
        *,
        runtime: Union[BinaryRuntime, AsyncBinaryRuntime],
        encoder: Optional[ProbeEncoder] = None,
        distribution: DistributionPolicy = RelativeSupport(),
        model_identity: Optional[ModelIdentity] = None,
    ) -> None:
        self.runtime = runtime
        self.encoder = encoder
        self.distribution = distribution
        self.model_identity = model_identity
        self._compiler = RuleCompiler()
        self.encoder = self._pipeline().encoder

    # Build a validated policy snapshot so future service edits do not change already-bound
    # evaluators.
    def _pipeline(self) -> EvaluationPipeline:
        return create_pipeline(
            runtime=self.runtime, encoder=self.encoder,
            distribution=self.distribution, model_identity=self.model_identity,
        )

    # Validate the model before compiling rules, preventing unsupported identities from reaching
    # any scorer.
    def _binding(
        self, model: str, questions: Mapping[str, Question],
    ) -> Tuple[EvaluationPipeline, DecisionPlan]:
        pipeline = self._pipeline()
        pipeline.validate_model(model)
        return pipeline, self._compiler.compile(questions)


class LLM2Jev(_EvaluationService):
    """Evaluate dynamic requests or bind reusable rules to a scoring runtime."""

    runtime: BinaryRuntime

    # Keep a concrete keyword-only signature for Python 3.8 introspection while sharing
    # configuration policy.
    def __init__(
        self, *, runtime: BinaryRuntime, encoder: Optional[ProbeEncoder] = None,
        distribution: DistributionPolicy = RelativeSupport(),
        model_identity: Optional[ModelIdentity] = None,
    ) -> None:
        super().__init__(
            runtime=runtime, encoder=encoder, distribution=distribution,
            model_identity=model_identity,
        )

    # Capture one rule plan and policy set; returned evaluators borrow rather than close the
    # runtime.
    def bind(self, *, model: str, questions: Mapping[str, Question]) -> BoundEvaluator:
        pipeline, plan = self._binding(model, questions)
        return BoundEvaluator(
            _runtime=self.runtime, _pipeline=pipeline,
            _plan=plan, model=model,
        )

    # Route one-shot requests through binding so dynamic and reusable evaluation have identical
    # semantics.
    def evaluate(self, request: JevRequest) -> JevResponse:
        return self.bind(model=request.model, questions=request.questions).evaluate(state=request.state)


class AsyncLLM2Jev(_EvaluationService):
    """The native async entry point using the same compiler and pipeline."""

    runtime: AsyncBinaryRuntime

    # Expose the asynchronous port explicitly without creating an event loop or acquiring model
    # resources.
    def __init__(
        self, *, runtime: AsyncBinaryRuntime, encoder: Optional[ProbeEncoder] = None,
        distribution: DistributionPolicy = RelativeSupport(),
        model_identity: Optional[ModelIdentity] = None,
    ) -> None:
        super().__init__(
            runtime=runtime, encoder=encoder, distribution=distribution,
            model_identity=model_identity,
        )

    # Binding is synchronous rule work; only the returned evaluator's model execution needs
    # awaiting.
    def bind(self, *, model: str, questions: Mapping[str, Question]) -> AsyncBoundEvaluator:
        pipeline, plan = self._binding(model, questions)
        return AsyncBoundEvaluator(
            _runtime=self.runtime, _pipeline=pipeline,
            _plan=plan, model=model,
        )

    # Reuse the binding path and propagate cancellation through the asynchronous scoring call.
    async def evaluate(self, request: JevRequest) -> JevResponse:
        return await self.bind(model=request.model, questions=request.questions).evaluate(state=request.state)
