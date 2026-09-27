"""Response envelopes separate machine precision from human-facing display.

The wire serializer delegates to checked answer values and reports usage without
inventing missing counters. The display writer preserves the established two-
decimal presentation while to_json keeps full floating-point precision. Neither
path mutates answers, and derived answer-family views are fresh dictionaries.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional, Sequence, Type, TypeVar

from .answers import Answer, ChoiceAnswer, NoulAnswer, ScoreAnswer
from .validation import model_name, named_members


AnswerT = TypeVar("AnswerT", ChoiceAnswer, NoulAnswer, ScoreAnswer)


class _DisplayWriter:
    """Recursive presentation policy; it never supplies machine-readable evidence."""

    # Scalar rendering is separate from container layout to keep indentation rules shared.
    def render(self, value: object, depth: int = 0) -> str:
        if isinstance(value, Mapping):
            fields = (
                json.dumps(key, ensure_ascii=False) + ": " + self.render(child, depth + 1)
                for key, child in value.items()
            )
            return self._container("{}", fields, depth)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            return self._container("[]", (self.render(child, depth + 1) for child in value), depth)
        if isinstance(value, float) and math.isfinite(value):
            return format(value, ".2f")
        return json.dumps(value, ensure_ascii=False)

    # Consume fragments once; empty arrays and objects remain compact in nested displays.
    @staticmethod
    def _container(delimiters: str, fragments: Iterable[str], depth: int) -> str:
        lines = ["  " * (depth + 1) + fragment for fragment in fragments]
        if not lines:
            return delimiters
        return delimiters[0] + "\n" + ",\n".join(lines) + "\n" + "  " * depth + delimiters[1]


@dataclass(frozen=True, init=False)
class Usage:
    """Measured token counts; None records absence rather than pretending to be zero."""

    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None

    # A boolean counter would silently coerce to an integer, so reject it explicitly.
    def __init__(self, *, input_tokens: Optional[int] = None, output_tokens: Optional[int] = None) -> None:
        counters = dict(input_tokens=input_tokens, output_tokens=output_tokens)
        for name, count in counters.items():
            if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 0):
                raise ValueError(f"{name} requires a nonnegative integer or an unknown value")
        for name, count in counters.items():
            object.__setattr__(self, name, count)

    # Unknown counters must survive serialization because clients distinguish them from zero.
    def to_dict(self) -> Dict[str, Optional[int]]:
        return dict(input_tokens=self.input_tokens, output_tokens=self.output_tokens)


@dataclass(frozen=True, init=False)
class JevResponse:
    """A model-labelled collection of checked answers and measured execution usage."""

    model: str
    answers: Mapping[str, Answer]
    usage: Usage

    # Take ownership of the answer envelope without copying immutable answer objects.
    def __init__(self, *, model: str, answers: Mapping[str, Answer], usage: Usage) -> None:
        selected_model = model_name(model)
        members = named_members(answers, field="answers", member_types=(ChoiceAnswer, ScoreAnswer, NoulAnswer))
        if not isinstance(usage, Usage):
            raise ValueError("response usage requires a Usage value")
        object.__setattr__(self, "model", selected_model)
        object.__setattr__(self, "answers", members)
        object.__setattr__(self, "usage", usage)

    # One typed selection policy serves all family views without caching mutable dictionaries.
    def _answers_of(self, family: Type[AnswerT]) -> Dict[str, AnswerT]:
        selected: Dict[str, AnswerT] = {}
        for identifier, answer in self.answers.items():
            if isinstance(answer, family):
                selected[identifier] = answer
        return selected

    # Dispatch consumers receive only categorical answers, in original request order.
    @property
    def choices(self) -> Dict[str, ChoiceAnswer]:
        return self._answers_of(ChoiceAnswer)

    # Ranking consumers receive checked expected levels together with their rubrics.
    @property
    def scores(self) -> Dict[str, ScoreAnswer]:
        return self._answers_of(ScoreAnswer)

    # Filtering consumers receive predicate probabilities without casting mixed answer values.
    @property
    def nouls(self) -> Dict[str, NoulAnswer]:
        return self._answers_of(NoulAnswer)

    # Machine serialization preserves precision; non-finite values fail instead of emitting extensions.
    def to_json(self, *, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False, indent=indent)

    # Display rounding is deliberately isolated from probability arithmetic and stored values.
    @property
    def json(self) -> str:
        return _DisplayWriter().render(self.to_dict())

    # Delegate answer shape to each domain value and allocate a new outer envelope.
    def to_dict(self) -> Dict[str, object]:
        members = {identifier: answer.to_dict() for identifier, answer in self.answers.items()}
        return dict(model=self.model, answers=members, usage=self.usage.to_dict())
