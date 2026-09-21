"""Interpret flat binary evidence using the partitions of a captured decision plan. Choice
selects a maximal normalized candidate, Score computes an ordinal expectation, and Noul
uses one support value or conditions an explicit label pair. Alignment and policy output
are checked before constructing domain answers.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple, cast

import math
from dataclasses import dataclass, field

from ..contracts import BinaryScores
from ..core.answers import Answer, ChoiceAnswer, NoulAnswer, ScoreAnswer
from ..core.response import JevResponse
from ..core.types import JSONContent, JSONValue
from ..utils.json import clone_content
from ..utils.probability import ordinal_expectation, support_values
from .compilation.plan import DecisionGroup, DecisionPlan
from .distribution import DistributionPolicy, RelativeSupport


# Validate the extension's output cardinality and unit mass before it can become a categorical
# answer.
def _normalize(
    probabilities: Sequence[float],
    distribution: DistributionPolicy,
) -> Tuple[float, ...]:
    normalized = support_values(tuple(distribution(probabilities)))
    if len(normalized) != len(probabilities):
        raise ValueError("distribution must preserve the number of probabilities")
    if not math.isclose(math.fsum(normalized), 1.0, abs_tol=1e-6):
        raise ValueError("normalized probabilities must sum to 1")
    return normalized


# Measure excess maximum mass over uniform support, scaled to one at certainty; this is not
# calibration.
def _concentration_above_uniform(probabilities: Sequence[float]) -> float:
    candidate_count = len(probabilities)
    if candidate_count <= 1:
        raise ValueError("concentration needs at least two alternatives")
    # Algebraically equivalent to (n * max(p) - 1) / (n - 1).
    uniform_mass = 1.0 / candidate_count
    excess = (max(probabilities) - uniform_mass) / (1.0 - uniform_mass)
    return max(0.0, min(excess, 1.0))


@dataclass(frozen=True, init=False)
class DecisionProjector:
    """Interpret ordered runtime evidence against an immutable decision plan."""

    distribution: DistributionPolicy = field(default_factory=RelativeSupport, repr=False)

    # Capture the configured probability policy as an immutable collaborator for every group in a
    # response.
    def __init__(
        self,
        *,
        distribution: DistributionPolicy = RelativeSupport(),
    ) -> None:
        object.__setattr__(self, "distribution", distribution)
        self.__post_init__()

    # Fail configuration errors at binding rather than after model work has produced expensive
    # evidence.
    def __post_init__(self) -> None:
        if not callable(self.distribution):
            raise TypeError("distribution must be callable")

    # Validate evidence length before partitioning it; preserve request order and reported usage
    # in the result.
    def project(self, *, plan: DecisionPlan, model: str, scores: BinaryScores) -> JevResponse:
        if not isinstance(scores, BinaryScores):
            raise TypeError("runtime must return BinaryScores")
        raw_probabilities = scores.yes_probabilities
        if len(raw_probabilities) != len(plan.candidates):
            raise ValueError("each binary task must have exactly one yes probability")
        answers: Dict[str, Answer] = {}
        offset = 0
        for group in plan.groups:
            count = len(group.candidates)
            raw = raw_probabilities[offset:offset + count]
            offset += count
            answers[group.question_id] = self._project_group(group, raw)

        return JevResponse(
            model=model,
            answers=answers,
            usage=scores.usage,
        )

    # Apply question-family semantics; only an explicit Noul pair requires categorical
    # conditioning.
    def _project_group(self, group: DecisionGroup, raw: Sequence[float]) -> Answer:
        if group.question_type == "noul":
            probability = _normalize(raw, self.distribution)[0] if len(raw) == 2 else raw[0]
            return NoulAnswer(noul=probability)
        probabilities = _normalize(raw, self.distribution)
        if group.question_type == "choice":
            return self._choice(group, probabilities)
        return self._score(group, probabilities)

    # Select the first maximal label in rule order, making tie handling deterministic across
    # executions.
    @staticmethod
    def _choice(group: DecisionGroup, probabilities: Sequence[float]) -> ChoiceAnswer:
        by_label = {
            cast(str, candidate.candidate): probability
            for candidate, probability in zip(group.candidates, probabilities)
        }
        return ChoiceAnswer(
            choice=max(by_label, key=by_label.__getitem__),
            confidence=_concentration_above_uniform(probabilities),
            probabilities=by_label,
        )

    # Join normalized support to ordinal levels and copy rubric descriptions into independently
    # owned answers.
    @staticmethod
    def _score(group: DecisionGroup, probabilities: Sequence[float]) -> ScoreAnswer:
        by_level = {
            cast(int, candidate.candidate): probability
            for candidate, probability in zip(group.candidates, probabilities)
        }
        return ScoreAnswer(
            score=ordinal_expectation(by_level),
            confidence=_concentration_above_uniform(probabilities),
            legend={
                cast(int, candidate.candidate): clone_content(cast(JSONContent, candidate.condition))
                for candidate in group.candidates
            },
            probabilities=by_level,
        )
