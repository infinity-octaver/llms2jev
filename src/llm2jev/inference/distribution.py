"""Probability policy for conditioning independent candidate support on an answer set.
Relative support divides each Bernoulli score by their total; absent total support
produces an explicit uniform distribution. This transformation is not calibration and
does not estimate mass outside the supplied candidates.
"""
from __future__ import annotations

from typing import Callable, Sequence, Tuple

import math
from dataclasses import dataclass


from ..utils.probability import support_values


DistributionPolicy = Callable[[Sequence[float]], Sequence[float]]


@dataclass(frozen=True)
class RelativeSupport:
    """Condition a decision on its candidate support, using equal mass at zero."""

    # Condition on the supplied candidate set; zero total evidence uses symmetry rather than
    # inventing a winner.
    def __call__(self, support: Sequence[float]) -> Tuple[float, ...]:
        values = support_values(support)
        mass = math.fsum(values)
        if mass == 0:
            return (1.0 / len(values),) * len(values)
        return tuple(value / mass for value in values)
