from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TypeAlias, cast

from ..core.answers import Answer, ChoiceAnswer, NoulAnswer, ScoreAnswer
from ..core.request import JevRequest
from ..core.response import JevResponse, Usage
from ..core.types import JSONContent
from ..utils.json import copy_json_content
from ..utils.probability import validate_probabilities
from .compilation.binary import BinaryQuestion, materialize_tasks
from .normalization import normalize_l1
from .compilation.compiler import compile_questions
from .compilation.plan import QuestionPlan


Normalizer: TypeAlias = Callable[[Sequence[float]], Sequence[float]]


def _normalize(
    probabilities: Sequence[float],
    normalizer: Normalizer,
) -> tuple[float, ...]:
    normalized = validate_probabilities(tuple(normalizer(probabilities)))
    if len(normalized) != len(probabilities):
        raise ValueError("normalizer must preserve the number of probabilities")
    if not math.isclose(math.fsum(normalized), 1.0, abs_tol=1e-6):
        raise ValueError("normalized probabilities must sum to 1")
    return normalized


def _confidence(probabilities: Sequence[float]) -> float:
    count = len(probabilities)
    if count < 2:
        raise ValueError("confidence requires at least two candidates")
    confidence = (count * max(probabilities) - 1) / (count - 1)
    return min(1.0, max(0.0, confidence))


def assemble_response(
    *,
    request: JevRequest,
    tasks: Sequence[BinaryQuestion],
    yes_probabilities: Sequence[float],
    usage: Usage | None = None,
    normalizer: Normalizer = normalize_l1,
) -> JevResponse:
    """Assemble binary yes probabilities into a Jev response."""

    task_values = tuple(tasks)
    plan = compile_questions(request.questions)
    expected_tasks = materialize_tasks(plan, request.state)
    if task_values != expected_tasks:
        raise ValueError("tasks must exactly match the compiled request")

    return assemble_plan(
        plan=plan, model=request.model,
        yes_probabilities=yes_probabilities, usage=usage, normalizer=normalizer,
    )


def assemble_plan(
    *,
    plan: QuestionPlan,
    model: str,
    yes_probabilities: Sequence[float],
    usage: Usage | None = None,
    normalizer: Normalizer = normalize_l1,
) -> JevResponse:
    """Assemble scores using only the execution-owned rule snapshot."""
    raw_probabilities = validate_probabilities(yes_probabilities)
    if len(raw_probabilities) != len(plan.candidates):
        raise ValueError("each binary task must have exactly one yes probability")
    answers: dict[str, Answer] = {}
    offset = 0
    for group in plan.groups:
        count = len(group.candidates)
        raw = raw_probabilities[offset:offset + count]
        offset += count
        candidates = [item.candidate for item in group.candidates]
        if group.question_type == "choice":
            probabilities = _normalize(raw, normalizer)
            by_label = {cast(str, label): probability for label, probability in zip(candidates, probabilities)}
            choice = max(by_label, key=by_label.__getitem__)
            answers[group.question_id] = ChoiceAnswer(
                choice=choice, confidence=_confidence(probabilities), probabilities=by_label,
            )
        elif group.question_type == "score":
            probabilities = _normalize(raw, normalizer)
            by_level = {cast(int, level): probability for level, probability in zip(candidates, probabilities)}
            answers[group.question_id] = ScoreAnswer(
                score=math.fsum(level * probability for level, probability in by_level.items()),
                confidence=_confidence(probabilities),
                legend={cast(int, item.candidate): copy_json_content(cast(JSONContent, item.condition))
                        for item in group.candidates},
                probabilities=by_level,
            )
        else:
            probability = _normalize(raw, normalizer)[0] if count == 2 else raw[0]
            answers[group.question_id] = NoulAnswer(noul=probability)

    return JevResponse(
        model=model,
        answers=answers,
        usage=usage if usage is not None else Usage(),
    )
