"""Validate domain boundaries before objects publish their fields.

These helpers own shape and ownership rules shared by request, question, and
answer values. They have no knowledge of model execution or wire routing.
Validation errors describe the violated contract without embedding user data.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple, Type, TypeVar, cast

from ..utils.json import clone_content, freeze_content
from .types import JSONContent, JSONValue


MemberT = TypeVar("MemberT")


# Check the root separately from the recursive copier: JSON scalars are not documents.
def document_snapshot(value: JSONContent, field: str, *, immutable: bool = False) -> JSONContent:
    document = isinstance(value, (str, Mapping, Sequence)) and not isinstance(value, (bytes, bytearray))
    if not document:
        raise ValueError(f"{field} requires text, an object, or an array")
    try:
        return freeze_content(value) if immutable else clone_content(value)
    except ValueError as error:
        raise ValueError(f"{field} requires finite, acyclic JSON content") from error


# Absence is a distinct protocol state, not an empty document to synthesize.
def optional_document(value: Optional[JSONContent], field: str) -> Optional[JSONContent]:
    return None if value is None else document_snapshot(value, field)


# Model identifiers reject whitespace-only values without normalizing an actual name.
def model_name(value: str) -> str:
    if isinstance(value, str) and value.strip():
        return value
    raise ValueError("model requires a nonblank string identifier")


# Detach the keyed envelope while retaining already-validated domain member objects.
def named_members(
    source: Mapping[str, MemberT], *, field: str,
    member_types: Tuple[Type[object], ...],
) -> Dict[str, MemberT]:
    if not isinstance(source, Mapping) or not source:
        raise ValueError(f"{field} requires at least one named member")
    result: Dict[str, MemberT] = {}
    for identifier, member in source.items():
        if not isinstance(identifier, str) or not identifier:
            raise ValueError(f"{field} identifiers must be nonempty strings")
        if not isinstance(member, member_types):
            raise ValueError(f"{field} contains an unsupported domain member")
        result[identifier] = cast(MemberT, member)
    return result
