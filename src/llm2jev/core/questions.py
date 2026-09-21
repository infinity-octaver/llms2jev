"""Question definitions capture caller intent without executing or compiling it.

Choice preserves named option order, Score preserves ordinal rubric order, and
Noul distinguishes an absent label pair from explicit true/false descriptions.
Construction takes defensive snapshots. Executability, such as Choice needing
two candidates, is checked later when application code binds a rule set.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, Dict, Mapping, Optional, Sequence

from ..utils.json import clone_content
from .types import JSONContent, JSONValue
from .validation import document_snapshot, optional_document


# Copy named predicates once; Choice and Noul share payload rules but not label vocabularies.
def _condition_snapshot(source: Mapping[str, Optional[JSONContent]]) -> Dict[str, Optional[JSONContent]]:
    if not isinstance(source, Mapping):
        raise ValueError("criteria require a mapping of labels to descriptions")
    result: Dict[str, Optional[JSONContent]] = {}
    for label, description in source.items():
        if not isinstance(label, str) or not label:
            raise ValueError("criterion labels must be nonempty strings")
        result[label] = optional_document(description, "criterion description")
    return result


# Preserve optional-field omission centrally, including empty-but-present instructions.
def _question_fields(kind: str, instructions: Optional[JSONContent]) -> Dict[str, object]:
    payload: Dict[str, object] = {"type": kind}
    if instructions is not None:
        payload["instructions"] = clone_content(instructions)
    return payload


@dataclass(frozen=True, init=False)
class Choice:
    """An ordered, named answer space; empty definitions remain serializable."""

    criteria: Mapping[str, Optional[JSONContent]] = field(repr=False)
    instructions: Optional[JSONContent] = field(default=None, repr=False)
    type: ClassVar[str] = "choice"

    # Validate into local snapshots first, then publish the complete immutable value.
    def __init__(
        self, *, criteria: Mapping[str, Optional[JSONContent]],
        instructions: Optional[JSONContent] = None,
    ) -> None:
        objective = optional_document(instructions, "instructions")
        conditions = _condition_snapshot(criteria)
        object.__setattr__(self, "instructions", objective)
        object.__setattr__(self, "criteria", conditions)

    # Return fresh containers so editing a request payload cannot edit this definition.
    def to_dict(self) -> Dict[str, object]:
        payload = _question_fields(self.type, self.instructions)
        payload["criteria"] = clone_content(self.criteria)
        return payload


@dataclass(frozen=True, init=False)
class Score:
    """An ordinal rubric whose equally spaced indices start at zero."""

    criteria: Sequence[JSONContent] = field(repr=False)
    instructions: Optional[JSONContent] = field(default=None, repr=False)
    type: ClassVar[str] = "score"

    # Preserve sequence order because projection interprets positions as numeric levels.
    def __init__(self, *, criteria: Sequence[JSONContent], instructions: Optional[JSONContent] = None) -> None:
        objective = optional_document(instructions, "instructions")
        if not isinstance(criteria, Sequence) or isinstance(criteria, (str, bytes, bytearray)):
            raise ValueError("a score rubric requires an ordered sequence")
        if len(criteria) not in range(2, 11):
            raise ValueError("a score rubric requires 2 through 10 levels")
        rubric = tuple(document_snapshot(level, "rubric level") for level in criteria)
        object.__setattr__(self, "instructions", objective)
        object.__setattr__(self, "criteria", rubric)

    # Encode tuple-backed rubric storage as a JSON array without exposing nested objects.
    def to_dict(self) -> Dict[str, object]:
        payload = _question_fields(self.type, self.instructions)
        payload["criteria"] = clone_content(self.criteria)
        return payload


@dataclass(frozen=True, init=False)
class Noul:
    """A predicate with optional explicit evidence for the two boolean labels."""

    instructions: Optional[JSONContent] = field(default=None, repr=False)
    criteria: Optional[Mapping[str, Optional[JSONContent]]] = field(default=None, repr=False)
    type: ClassVar[str] = "noul"

    # Keep None distinct from an empty mapping; the wire representation preserves both.
    def __init__(
        self, *, instructions: Optional[JSONContent] = None,
        criteria: Optional[Mapping[str, Optional[JSONContent]]] = None,
    ) -> None:
        objective = optional_document(instructions, "instructions")
        conditions = None if criteria is None else _condition_snapshot(criteria)
        if conditions is not None and set(conditions).difference(("true", "false")):
            raise ValueError("noul criteria accept only the true and false labels")
        object.__setattr__(self, "instructions", objective)
        object.__setattr__(self, "criteria", conditions)

    # An omitted pair means an instruction-only predicate, not an invented negative rule.
    def to_dict(self) -> Dict[str, object]:
        payload = _question_fields(self.type, self.instructions)
        if self.criteria is not None:
            payload["criteria"] = clone_content(self.criteria)
        return payload
