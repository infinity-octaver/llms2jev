from __future__ import annotations

from collections.abc import Mapping

from ...contracts import InvalidRequestError
from ...core.questions import Choice, Noul, Score
from ...core.request import Question
from ...core.types import Candidate, JSONContent, QuestionType
from ...utils.json import freeze_json_content
from .plan import CandidateSpec, QuestionGroup, QuestionPlan


def compile_questions(
    questions: Mapping[str, Question], *, executable: bool = True,
) -> QuestionPlan:
    """Validate and snapshot rules without binding any input state."""

    if not isinstance(questions, Mapping) or not questions:
        raise InvalidRequestError("questions must contain at least one question")
    groups: list[QuestionGroup] = []
    for question_id, source in tuple(questions.items()):
        if not isinstance(question_id, str) or not question_id:
            raise InvalidRequestError("question IDs must be non-empty strings")
        if not isinstance(source, (Choice, Score, Noul)):
            raise InvalidRequestError("questions must contain Choice, Score, or Noul instances")
        question: Question
        question_type: QuestionType
        entries: tuple[tuple[Candidate, JSONContent | None], ...]
        # Revalidate public mutable containers at the execution boundary.
        try:
            if isinstance(source, Choice):
                question_type = "choice"
                question = Choice(instructions=source.instructions, criteria=source.criteria)
                if not question.criteria or (executable and len(question.criteria) < 2):
                    message = ("choice questions require at least two candidates" if executable
                               else "choice questions must contain criteria")
                    raise ValueError(message)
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
        objective = freeze_json_content(question.instructions)
        candidates = tuple(CandidateSpec(
            question_id=question_id,
            question_type=question_type,
            candidate=candidate,
            objective=objective,
            condition=freeze_json_content(condition),
        ) for candidate, condition in entries)
        groups.append(QuestionGroup(
            question_id=question_id, question_type=question_type, candidates=candidates,
        ))
    return QuestionPlan(groups=tuple(groups))
