"""Checked decision values connect mathematical evidence to the Jev wire schema.

Answers validate their own invariants even when constructed without the inference
pipeline. Choice must select a maximum; Score must equal its rubric expectation;
Noul is a label-conditioned scalar. Confidence remains a concentration measure,
not a calibrated likelihood of correctness. Exported mappings are detached.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar, Dict, Mapping, Union

from ..utils.json import clone_content
from ..utils.probability import categorical_mass, ordinal_expectation, probability_mass
from .types import JSONContent, JSONValue
from .validation import document_snapshot


# A rubric must define every ordinal position; boolean keys cannot masquerade as 0/1.
def _rubric_snapshot(source: Mapping[int, JSONContent]) -> Dict[int, JSONContent]:
    if not isinstance(source, Mapping) or not source:
        raise ValueError("an answer rubric requires at least one level")
    positions = tuple(source)
    if any(isinstance(position, bool) or not isinstance(position, int) for position in positions):
        raise ValueError("rubric positions require integer keys")
    if sorted(positions) != list(range(len(positions))):
        raise ValueError("rubric positions must cover consecutive indices beginning at zero")
    return {position: document_snapshot(source[position], "rubric description") for position in positions}


@dataclass(frozen=True, init=False)
class ChoiceAnswer:
    """One maximal candidate and a categorical distribution over named alternatives."""

    choice: str
    confidence: float
    probabilities: Mapping[str, float]
    type: ClassVar[str] = "choice"

    # Reject inconsistent selections before storing a detached unit-mass distribution.
    def __init__(self, *, choice: str, confidence: float, probabilities: Mapping[str, float]) -> None:
        probability_mass(confidence, "confidence")
        mass = categorical_mass(probabilities)
        if any(not isinstance(label, str) or not label for label in mass):
            raise ValueError("choice probabilities require named alternatives")
        if not isinstance(choice, str) or choice not in mass:
            raise ValueError("the selected alternative must belong to the distribution")
        if not math.isclose(mass[choice], max(mass.values()), abs_tol=1e-12):
            raise ValueError("the selected alternative must maximize probability")
        object.__setattr__(self, "choice", choice)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "probabilities", mass)

    # Wire spelling is protocol-owned; returning a new mapping isolates later edits.
    def to_dict(self) -> Dict[str, object]:
        return dict(
            type=self.type, choice=self.choice, confidence=self.confidence,
            probabilities=dict(self.probabilities),
        )


@dataclass(frozen=True, init=False)
class ScoreAnswer:
    """An expected ordinal position accompanied by the rubric needed to interpret it."""

    score: float
    confidence: float
    legend: Mapping[int, JSONContent]
    probabilities: Mapping[int, float]
    type: ClassVar[str] = "score"

    # Validate the rubric/distribution join and expectation as one atomic domain invariant.
    def __init__(
        self, *, score: float, confidence: float,
        legend: Mapping[int, JSONContent], probabilities: Mapping[int, float],
    ) -> None:
        rubric = _rubric_snapshot(legend)
        mass = categorical_mass(probabilities)
        probability_mass(confidence, "confidence")
        invalid_positions = any(isinstance(position, bool) or not isinstance(position, int) for position in mass)
        if invalid_positions or mass.keys() != rubric.keys():
            raise ValueError("score mass and rubric must describe identical integer positions")
        if isinstance(score, bool) or not isinstance(score, (float, int)) or not math.isfinite(score):
            raise ValueError("expected score requires a finite numeric value")
        if not math.isclose(score, ordinal_expectation(mass), abs_tol=1e-6):
            raise ValueError("score disagrees with the expectation of its ordinal distribution")
        object.__setattr__(self, "score", score)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "legend", rubric)
        object.__setattr__(self, "probabilities", mass)

    # JSON object keys are strings even though arithmetic uses integer rubric positions.
    def to_dict(self) -> Dict[str, object]:
        descriptions = {str(position): clone_content(value) for position, value in self.legend.items()}
        mass = {str(position): weight for position, weight in self.probabilities.items()}
        return dict(
            type=self.type, score=self.score, confidence=self.confidence,
            legend=descriptions, probabilities=mass,
        )


@dataclass(frozen=True, init=False)
class NoulAnswer:
    """Scalar support for the true label, conditional on the configured label pair."""

    noul: float
    type: ClassVar[str] = "noul"

    # Scalar validation belongs here so direct Python construction matches projected output.
    def __init__(self, *, noul: float) -> None:
        probability_mass(noul, "noul")
        object.__setattr__(self, "noul", noul)

    # Keep the discriminator explicit; a bare number would lose question-family identity.
    def to_dict(self) -> Dict[str, object]:
        return dict(type=self.type, noul=self.noul)


Answer = Union[ChoiceAnswer, ScoreAnswer, NoulAnswer]
