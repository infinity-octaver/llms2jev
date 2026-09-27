"""Recursive JSON and discriminator vocabulary for domain and execution contracts. State
accepts document roots, while JSONValue also describes nested scalars. These aliases
describe shape only; domain constructors enforce finite content and ownership. Python
3.8-compatible typing forms support runtime introspection.
"""
from __future__ import annotations

from typing import Literal, Mapping, Optional, Sequence, Union


# Modules exposing these recursive aliases also import JSONValue so that
# get_type_hints can resolve the forward reference in the caller's namespace.
JSONValue = Optional[Union[str, int, float, bool, Mapping[str, 'JSONValue'], Sequence['JSONValue']]]
JSONContent = Union[str, Mapping[str, JSONValue], Sequence[JSONValue]]
State = JSONContent

QuestionType = Literal['choice', 'score', 'noul']
Candidate = Union[str, int]
