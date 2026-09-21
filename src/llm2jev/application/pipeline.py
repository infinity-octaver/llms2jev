from __future__ import annotations

from dataclasses import dataclass, field

from ..contracts import BinaryLabels, BinaryScores, ChatPrompt, InvalidRequestError, ModelIdentity
from ..core.response import JevResponse
from ..core.types import State
from ..inference.assembler import Normalizer, assemble_plan
from ..inference.compilation.binary import BinaryQuestion
from ..inference.compilation.plan import QuestionPlan
from ..inference.normalization import normalize_l1
from ..inference.prompt import DefaultPromptRenderer, PromptRenderer
from ..utils.json import freeze_json_content, is_json_content


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparedEvaluation:
    plan: QuestionPlan = field(repr=False)
    model: str
    state: State = field(repr=False)
    prompts: tuple[ChatPrompt, ...] = field(repr=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluationPipeline:
    """The shared, model-independent preparation and assembly boundary."""

    renderer: PromptRenderer = field(repr=False)
    normalizer: Normalizer = field(default=normalize_l1, repr=False)
    model_identity: ModelIdentity | None = None

    def validate_model(self, model: str) -> None:
        if not isinstance(model, str) or not model.strip():
            raise InvalidRequestError("model must be a non-empty string")
        if self.model_identity is not None:
            self.model_identity.validate(model)

    def prepare(self, *, plan: QuestionPlan, model: str, state: State) -> PreparedEvaluation:
        self.validate_model(model)
        if not is_json_content(state):
            raise InvalidRequestError("state must be finite JSON content")
        snapshot = freeze_json_content(state)
        prompts = tuple(self.renderer.render(BinaryQuestion._from_snapshot(
            candidate=candidate, state=snapshot,
        )) for candidate in plan.candidates)
        return PreparedEvaluation(plan=plan, model=model, state=snapshot, prompts=prompts)

    def finish(self, prepared: PreparedEvaluation, output: BinaryScores) -> JevResponse:
        if not isinstance(output, BinaryScores):
            raise TypeError("runtime must return BinaryScores")
        return assemble_plan(
            plan=prepared.plan, model=prepared.model,
            yes_probabilities=output.yes_probabilities, usage=output.usage,
            normalizer=self.normalizer,
        )


def create_pipeline(
    *, runtime: object, renderer: PromptRenderer | None,
    normalizer: Normalizer, model_identity: ModelIdentity | None,
) -> EvaluationPipeline:
    if not callable(normalizer):
        raise TypeError("normalizer must be callable")
    # Label metadata is optional for third-party implementations of the score protocol.
    labels = getattr(runtime, "labels", None)
    if labels is not None and not isinstance(labels, BinaryLabels):
        raise TypeError("runtime labels must be BinaryLabels")
    selected = renderer if renderer is not None else DefaultPromptRenderer(
        labels=labels if labels is not None else BinaryLabels(),
    )
    if not callable(getattr(selected, "render", None)):
        raise TypeError("renderer must implement render")
    if isinstance(selected, DefaultPromptRenderer) and labels is not None and selected.labels != labels:
        raise ValueError("renderer and runtime must use the same binary labels")
    if model_identity is not None and not isinstance(model_identity, ModelIdentity):
        raise TypeError("model_identity must be ModelIdentity")
    return EvaluationPipeline(
        renderer=selected, normalizer=normalizer, model_identity=model_identity,
    )
