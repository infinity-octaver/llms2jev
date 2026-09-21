"""Decode the wire envelope without a web framework or model dependency.

Discriminator dispatch selects a domain constructor; that constructor remains
the single owner of field validation and defensive copying. This avoids a
second schema that can drift from Python calls. Unknown envelope fields remain
ignored for wire compatibility, while missing required fields fail explicitly.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Type, cast

from ..core.questions import Choice, Noul, Score
from ..core.request import JevRequest, Question
from ..core.types import State, JSONValue


_QUESTION_CONSTRUCTORS: Dict[str, Type[Question]] = {"choice": Choice, "score": Score, "noul": Noul}
_REQUIRED_ENVELOPE_FIELDS = frozenset(("state", "model", "questions"))


# Interpret only transport discriminators; domain constructors own payload shape and content rules.
def _decode_definition(payload: object) -> Question:
    if not isinstance(payload, Mapping):
        raise ValueError("a question definition requires an object")
    discriminator = payload.get("type")
    if not isinstance(discriminator, str) or discriminator not in _QUESTION_CONSTRUCTORS:
        raise ValueError("unsupported question discriminator")
    if discriminator != "noul" and "criteria" not in payload:
        raise ValueError("this question family requires criteria")
    arguments: Dict[str, Any] = {"instructions": payload.get("instructions")}
    if "criteria" in payload:
        arguments["criteria"] = payload["criteria"]
    return _QUESTION_CONSTRUCTORS[discriminator](**arguments)


# Reject incomplete envelopes before decoding members; never interpolate received content in errors.
def parse_request(payload: object) -> JevRequest:
    if not isinstance(payload, Mapping):
        raise ValueError("the request envelope requires an object")
    missing = _REQUIRED_ENVELOPE_FIELDS.difference(payload)
    if missing:
        raise ValueError("missing required request fields: " + ", ".join(sorted(missing)))
    definitions = payload["questions"]
    if not isinstance(definitions, Mapping):
        raise ValueError("questions require a named object collection")
    decoded = {identifier: _decode_definition(value) for identifier, value in definitions.items()}
    return JevRequest(model=payload["model"], state=cast(State, payload["state"]), questions=decoded)
