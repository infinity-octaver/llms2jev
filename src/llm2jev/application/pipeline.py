"""Shared preparation and completion boundary for both execution modes. An evaluation
freezes one state tree and attaches it to the precompiled candidates before encoding.
Runtime calls occur outside this module; completion interprets evidence only against the
captured plan, never mutable source rules.
"""
from __future__ import annotations

from typing import Optional, Tuple

from dataclasses import dataclass, field

from ..contracts import BinaryLabels, BinaryScores, ChatPrompt, InvalidRequestError, ModelIdentity
from ..core.response import JevResponse
from ..core.types import State, JSONValue
from ..core.validation import document_snapshot, model_name
from ..inference.projection import DecisionProjector
from ..inference.probes import CandidateProbe
from ..inference.compilation.plan import DecisionPlan
from ..inference.distribution import DistributionPolicy
from ..inference.encoding import StructuredProbeEncoder, ProbeEncoder


@dataclass(frozen=True, init=False)
class PreparedEvaluation:
    plan: DecisionPlan = field(repr=False)
    model: str
    state: State = field(repr=False)
    prompts: Tuple[ChatPrompt, ...] = field(repr=False)

    # Keep plan, frozen state, and rendered prompts together for one evaluation's alignment and
    # lifetime.
    def __init__(
        self,
        *,
        plan: DecisionPlan,
        model: str,
        state: State,
        prompts: Tuple[ChatPrompt, ...],
    ) -> None:
        object.__setattr__(self, "plan", plan)
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "state", state)
        object.__setattr__(self, "prompts", prompts)


@dataclass(frozen=True, init=False)
class EvaluationPipeline:
    """The shared, model-independent preparation and assembly boundary."""

    encoder: ProbeEncoder = field(repr=False)
    projector: DecisionProjector = field(repr=False)
    model_identity: Optional[ModelIdentity] = None

    # Capture encoding, projection, and optional identity policy without importing a concrete
    # provider.
    def __init__(
        self,
        *,
        encoder: ProbeEncoder,
        projector: DecisionProjector,
        model_identity: Optional[ModelIdentity] = None,
    ) -> None:
        object.__setattr__(self, "encoder", encoder)
        object.__setattr__(self, "projector", projector)
        object.__setattr__(self, "model_identity", model_identity)

    # Reject invalid or unserved names before candidate materialization or runtime access.
    def validate_model(self, model: str) -> None:
        try:
            model_name(model)
        except ValueError as error:
            raise InvalidRequestError(str(error)) from error
        if self.model_identity is not None:
            self.model_identity.validate(model)

    # Freeze one state tree, share it across candidate views, and materialize prompts in plan
    # order.
    def prepare(self, *, plan: DecisionPlan, model: str, state: State) -> PreparedEvaluation:
        self.validate_model(model)
        try:
            snapshot = document_snapshot(state, "state", immutable=True)
        except ValueError as error:
            raise InvalidRequestError(str(error)) from error
        prompts = tuple(self.encoder.encode(CandidateProbe._from_snapshot(
            candidate=candidate, state=snapshot,
        )) for candidate in plan.candidates)
        return PreparedEvaluation(plan=plan, model=model, state=snapshot, prompts=prompts)

    # Interpret runtime evidence using the prepared plan, never by rereading caller-owned question
    # mappings.
    def finish(self, prepared: PreparedEvaluation, output: BinaryScores) -> JevResponse:
        return self.projector.project(
            plan=prepared.plan, model=prepared.model, scores=output,
        )


# Resolve default labels once and check extension compatibility before creating shared execution
# policy.
def create_pipeline(
    *, runtime: object, encoder: Optional[ProbeEncoder],
    distribution: DistributionPolicy, model_identity: Optional[ModelIdentity],
) -> EvaluationPipeline:
    # Label metadata is optional for third-party implementations of the score protocol.
    labels = getattr(runtime, "labels", None)
    if labels is not None and not isinstance(labels, BinaryLabels):
        raise TypeError("runtime labels must be BinaryLabels")
    selected = encoder if encoder is not None else StructuredProbeEncoder(
        labels=labels if labels is not None else BinaryLabels(),
    )
    if not callable(getattr(selected, "encode", None)):
        raise TypeError("encoder must implement encode")
    if isinstance(selected, StructuredProbeEncoder) and labels is not None and selected.labels != labels:
        raise ValueError("encoder and runtime must use the same binary labels")
    if model_identity is not None and not isinstance(model_identity, ModelIdentity):
        raise TypeError("model_identity must be ModelIdentity")
    return EvaluationPipeline(
        encoder=selected, projector=DecisionProjector(distribution=distribution),
        model_identity=model_identity,
    )
