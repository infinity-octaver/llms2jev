"""Immutable records describing the layout of compiled candidate evidence. A criterion owns
its rule metadata, a group defines one answer partition, and a plan supplies the
flattened scoring order. Input state and rendered prompts belong to application
execution, not these reusable objects.
"""
from __future__ import annotations

from typing import Optional, Tuple

from dataclasses import dataclass, field

from ...core.types import Candidate, JSONContent, QuestionType, JSONValue


@dataclass(frozen=True, init=False)
class CriterionSpec:
    question_id: str = field(repr=False)
    question_type: QuestionType
    candidate: Candidate = field(repr=False)
    objective: Optional[JSONContent] = field(repr=False)
    condition: Optional[JSONContent] = field(repr=False)

    # Store one validated candidate's rule metadata; no input context belongs in this reusable
    # record.
    def __init__(
        self,
        *,
        question_id: str,
        question_type: QuestionType,
        candidate: Candidate,
        objective: Optional[JSONContent],
        condition: Optional[JSONContent],
    ) -> None:
        object.__setattr__(self, "question_id", question_id)
        object.__setattr__(self, "question_type", question_type)
        object.__setattr__(self, "candidate", candidate)
        object.__setattr__(self, "objective", objective)
        object.__setattr__(self, "condition", condition)


@dataclass(frozen=True, init=False)
class DecisionGroup:
    question_id: str = field(repr=False)
    question_type: QuestionType
    candidates: Tuple[CriterionSpec, ...] = field(repr=False)

    # Capture an answer partition whose candidate order defines the corresponding evidence slice.
    def __init__(
        self,
        *,
        question_id: str,
        question_type: QuestionType,
        candidates: Tuple[CriterionSpec, ...],
    ) -> None:
        object.__setattr__(self, "question_id", question_id)
        object.__setattr__(self, "question_type", question_type)
        object.__setattr__(self, "candidates", candidates)


@dataclass(frozen=True, init=False)
class DecisionPlan:
    groups: Tuple[DecisionGroup, ...] = field(repr=False)

    candidates: Tuple[CriterionSpec, ...] = field(repr=False, init=False)

    # Own the ordered group sequence and derive a single canonical flattened candidate layout.
    def __init__(
        self,
        *,
        groups: Tuple[DecisionGroup, ...],
    ) -> None:
        object.__setattr__(self, "groups", groups)
        self.__post_init__()

    # Flatten groups once at binding so repeated evaluations reuse exactly the same scoring
    # alignment.
    def __post_init__(self) -> None:
        object.__setattr__(self, "candidates", tuple(
            candidate for group in self.groups for candidate in group.candidates
        ))
