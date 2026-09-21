from __future__ import annotations

from dataclasses import dataclass, field

from ...core.types import Candidate, JSONContent, QuestionType


@dataclass(frozen=True, slots=True, kw_only=True)
class CandidateSpec:
    question_id: str = field(repr=False)
    question_type: QuestionType
    candidate: Candidate = field(repr=False)
    objective: JSONContent | None = field(repr=False)
    condition: JSONContent | None = field(repr=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class QuestionGroup:
    question_id: str = field(repr=False)
    question_type: QuestionType
    candidates: tuple[CandidateSpec, ...] = field(repr=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class QuestionPlan:
    groups: tuple[QuestionGroup, ...] = field(repr=False)

    candidates: tuple[CandidateSpec, ...] = field(repr=False, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidates", tuple(
            candidate for group in self.groups for candidate in group.candidates
        ))
