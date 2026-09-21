"""Compile reusable definitions into an ordered, state-independent candidate plan. Binding
revalidates public containers because callers may have edited nested criteria since
construction. Immutable snapshots preserve candidate alignment across later input
mutation and concurrent evaluation; no model work occurs here.
"""
from __future__ import annotations

from typing import List, Mapping, Optional, Tuple


from ...contracts import InvalidRequestError
from ...core.questions import Choice, Noul, Score
from ...core.request import Question
from ...core.types import Candidate, JSONContent, QuestionType, JSONValue
from ...utils.json import freeze_content
from .plan import CriterionSpec, DecisionGroup, DecisionPlan


class RuleCompiler:
    """Validate executable rules and freeze their ordered candidate layout."""

    # Revalidate public definitions, preserve insertion order, and freeze rule content without
    # attaching a record.
    def compile(self, questions: Mapping[str, Question]) -> DecisionPlan:
        """Validate and snapshot rules without binding any input state."""

        if not isinstance(questions, Mapping) or not questions:
            raise InvalidRequestError("questions must contain at least one question")
        groups: List[DecisionGroup] = []
        for question_id, source in tuple(questions.items()):
            if not isinstance(question_id, str) or not question_id:
                raise InvalidRequestError("question IDs must be non-empty strings")
            if not isinstance(source, (Choice, Score, Noul)):
                raise InvalidRequestError("questions must contain Choice, Score, or Noul instances")
            question: Question
            question_type: QuestionType
            entries: Tuple[Tuple[Candidate, Optional[JSONContent]], ...]
            # Revalidate public mutable containers at the execution boundary.
            try:
                if isinstance(source, Choice):
                    question_type = "choice"
                    question = Choice(instructions=source.instructions, criteria=source.criteria)
                    if len(question.criteria) < 2:
                        raise ValueError("choice questions require at least two candidates")
                    entries = tuple(question.criteria.items())
                elif isinstance(source, Score):
                    question_type = "score"
                    question = Score(instructions=source.instructions, criteria=source.criteria)
                    entries = tuple(enumerate(question.criteria))
                else:
                    question_type = "noul"
                    question = Noul(instructions=source.instructions, criteria=source.criteria)
                    criteria = question.criteria or {}
                    entries = tuple((key, criteria.get(key)) for key in (
                        ("true", "false") if criteria else ("true",)
                    ))
            except (TypeError, ValueError) as error:
                raise InvalidRequestError(str(error)) from error
            objective = freeze_content(question.instructions)
            candidates = tuple(CriterionSpec(
                question_id=question_id,
                question_type=question_type,
                candidate=candidate,
                objective=objective,
                condition=freeze_content(condition),
            ) for candidate, condition in entries)
            groups.append(DecisionGroup(
                question_id=question_id, question_type=question_type, candidates=candidates,
            ))
        return DecisionPlan(groups=tuple(groups))
