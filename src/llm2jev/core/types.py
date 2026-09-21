from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, TypeAlias


JSONValue: TypeAlias = str | int | float | bool | None | Mapping[str, "JSONValue"] | Sequence["JSONValue"]
JSONContent: TypeAlias = str | Mapping[str, JSONValue] | Sequence[JSONValue]
State: TypeAlias = JSONContent

QuestionType: TypeAlias = Literal["choice", "score", "noul"]
Candidate: TypeAlias = str | int
