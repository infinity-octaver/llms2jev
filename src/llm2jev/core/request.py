"""The request envelope binds named questions to one model label and one input.

Requests own their input tree and mapping envelope. They do not own a runtime,
compile candidates, or retain execution state. Binding later revalidates mutable
question containers before creating the immutable plan used during inference.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Union

from ..utils.json import clone_content
from .questions import Choice, Noul, Score
from .types import State, JSONValue
from .validation import document_snapshot, model_name, named_members


Question = Union[Choice, Score, Noul]


@dataclass(frozen=True, init=False)
class JevRequest:
    """A validated input envelope; sensitive rule and state data stay out of repr."""

    state: State = field(repr=False)
    model: str
    questions: Mapping[str, Question] = field(repr=False)

    # Validate all boundaries before publishing fields, preserving caller model spelling.
    def __init__(self, *, state: State, model: str, questions: Mapping[str, Question]) -> None:
        selected_model = model_name(model)
        input_snapshot = document_snapshot(state, "state")
        definitions = named_members(questions, field="questions", member_types=(Choice, Score, Noul))
        object.__setattr__(self, "model", selected_model)
        object.__setattr__(self, "state", input_snapshot)
        object.__setattr__(self, "questions", definitions)

    # Serialization is an explicit public boundary, not an export of the object's storage.
    def to_dict(self) -> Dict[str, object]:
        definitions = {identifier: definition.to_dict() for identifier, definition in self.questions.items()}
        return dict(model=self.model, state=clone_content(self.state), questions=definitions)
