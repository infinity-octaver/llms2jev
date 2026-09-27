"""Numeric contracts shared by scoring evidence and categorical answers.

A support vector contains independent Bernoulli probabilities and need not sum
to one. A categorical distribution represents mutually exclusive alternatives
and must have unit mass. Keeping those contracts separate prevents accidental
normalization at the runtime boundary. Errors identify fields, never labels.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Mapping, Tuple, TypeVar


LabelT = TypeVar("LabelT")
MASS_TOLERANCE = 1e-6


# Booleans are numeric in Python but are not measured probabilities in this contract.
def probability_mass(value: float, field: str = "probability") -> float:
    numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
    if numeric and 0 <= value <= 1:
        converted = float(value)
        if math.isfinite(converted) and 0.0 <= converted <= 1.0:
            return converted
    raise ValueError(f"{field} requires finite numeric mass in [0, 1]")


# Materialize once to preserve candidate order and reject a scorer with no evidence.
def support_values(source: Iterable[float]) -> Tuple[float, ...]:
    result = tuple(map(probability_mass, source))
    if result:
        return result
    raise ValueError("candidate support cannot be empty")


# Validate unit mass without altering it; normalization belongs to inference policy.
def categorical_mass(source: Mapping[LabelT, float]) -> Dict[LabelT, float]:
    labels = tuple(source)
    weights = support_values(source[label] for label in labels)
    total = math.fsum(weights)
    if not math.isclose(total, 1.0, abs_tol=MASS_TOLERANCE):
        raise ValueError("categorical probability mass must sum to one")
    return dict(zip(labels, weights))


# Integer rubric indices encode equal spacing; use compensated summation for small masses.
def ordinal_expectation(distribution: Mapping[int, float]) -> float:
    return math.fsum(position * weight for position, weight in distribution.items())
