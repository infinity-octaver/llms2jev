"""Per-candidate views combining a rule snapshot with one evaluation-owned context. Public
construction validates and copies untrusted content; internal materialization borrows
already-frozen snapshots to avoid multiplying large state trees. Diagnostic
representations omit all rule and record content.
"""
from __future__ import annotations

from typing import Optional

from dataclasses import dataclass, field

from ..core.types import Candidate, JSONContent, QuestionType, State, JSONValue
from ..utils.json import clone_content, is_content


from .compilation.plan import CriterionSpec


@dataclass(frozen=True, init=False)
class CandidateProbe:
    """One candidate's rule evidence bound to the context of an individual record."""

    question_id: str = field(repr=False)
    question_type: QuestionType
    candidate: Candidate = field(repr=False)
    context: State = field(repr=False)
    objective: Optional[JSONContent] = field(repr=False)
    condition: Optional[JSONContent] = field(repr=False)

    # Public probe construction copies caller content; internal execution can instead borrow
    # frozen snapshots.
    def __init__(
        self,
        *,
        question_id: str,
        question_type: QuestionType,
        candidate: Candidate,
        context: State,
        objective: Optional[JSONContent],
        condition: Optional[JSONContent],
    ) -> None:
        object.__setattr__(self, "question_id", question_id)
        object.__setattr__(self, "question_type", question_type)
        object.__setattr__(self, "candidate", candidate)
        object.__setattr__(self, "context", context)
        object.__setattr__(self, "objective", objective)
        object.__setattr__(self, "condition", condition)
        self.__post_init__()

    # Check question-family candidate rules and isolate mutable context before exposing an
    # encoder-facing view.
    def __post_init__(self) -> None:
        if not isinstance(self.question_id, str) or not self.question_id:
            raise ValueError("question_id must be a non-empty string")
        if self.question_type not in {"choice", "score", "noul"}:
            raise ValueError("question_type must be choice, score, or noul")
        if not is_content(self.context):
            raise ValueError("context must be a string, JSON object, or JSON array")
        for field, value in (
            ("objective", self.objective),
            ("condition", self.condition),
        ):
            if value is not None and not is_content(value):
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

        object.__setattr__(self, "context", clone_content(self.context))
        if self.objective is not None:
            object.__setattr__(self, "objective", clone_content(self.objective))
        if self.condition is not None:
            object.__setattr__(self, "condition", clone_content(self.condition))

    # Borrow already-validated immutable state and criterion fields to avoid one deep copy per
    # candidate.
    @classmethod
    def _from_snapshot(cls, *, candidate: CriterionSpec, state: State) -> CandidateProbe:
        """Bind a validated candidate to an immutable execution-owned state."""
        result = object.__new__(cls)
        for name in ("question_id", "question_type", "candidate", "objective", "condition"):
            object.__setattr__(result, name, getattr(candidate, name))
        object.__setattr__(result, "context", state)
        return result
