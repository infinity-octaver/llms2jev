from __future__ import annotations

from dataclasses import dataclass, field

from ...core.request import JevRequest
from ...core.types import Candidate, JSONContent, QuestionType, State
from ...utils.json import copy_json_content, is_json_content


from .compiler import compile_questions
from .plan import CandidateSpec, QuestionPlan


@dataclass(frozen=True, slots=True, kw_only=True)
class BinaryQuestion:
    """A model-independent yes/no task compiled from a Jev question."""

    question_id: str = field(repr=False)
    question_type: QuestionType
    candidate: Candidate = field(repr=False)
    context: State = field(repr=False)
    objective: JSONContent | None = field(repr=False)
    condition: JSONContent | None = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.question_id, str) or not self.question_id:
            raise ValueError("question_id must be a non-empty string")
        if self.question_type not in {"choice", "score", "noul"}:
            raise ValueError("question_type must be choice, score, or noul")
        if not is_json_content(self.context):
            raise ValueError("context must be a string, JSON object, or JSON array")
        for field, value in (
            ("objective", self.objective),
            ("condition", self.condition),
        ):
            if value is not None and not is_json_content(value):
                raise ValueError(f"{field} must be JSON content or None")

        if self.question_type == "choice" and (
            not isinstance(self.candidate, str) or not self.candidate
        ):
            raise ValueError("choice candidate must be a non-empty string")
        if self.question_type == "score" and (
            isinstance(self.candidate, bool)
            or not isinstance(self.candidate, int)
            or self.candidate < 0
        ):
            raise ValueError("score candidate must be a non-negative integer")
        if self.question_type == "noul" and self.candidate not in {"true", "false"}:
            raise ValueError('noul candidate must be "true" or "false"')

        object.__setattr__(self, "context", copy_json_content(self.context))
        if self.objective is not None:
            object.__setattr__(self, "objective", copy_json_content(self.objective))
        if self.condition is not None:
            object.__setattr__(self, "condition", copy_json_content(self.condition))

    @classmethod
    def _from_snapshot(cls, *, candidate: CandidateSpec, state: State) -> BinaryQuestion:
        """Bind a validated candidate to an immutable execution-owned state."""
        result = object.__new__(cls)
        for name in ("question_id", "question_type", "candidate", "objective", "condition"):
            object.__setattr__(result, name, getattr(candidate, name))
        object.__setattr__(result, "context", state)
        return result


def compile_binary_questions(request: JevRequest) -> tuple[BinaryQuestion, ...]:
    """Materialize independent public binary tasks in request order."""
    plan = compile_questions(request.questions, executable=False)
    return materialize_tasks(plan, request.state)


def materialize_tasks(plan: QuestionPlan, state: State) -> tuple[BinaryQuestion, ...]:
    """Export independent binary tasks from a validated question plan."""
    return tuple(BinaryQuestion(
        question_id=candidate.question_id,
        question_type=candidate.question_type,
        candidate=candidate.candidate,
        context=state,
        objective=candidate.objective,
        condition=candidate.condition,
    ) for candidate in plan.candidates)
