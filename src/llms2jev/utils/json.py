"""Own traversal of finite JSON trees and the copies crossing domain boundaries.

The same depth-first visitor validates, clones, or freezes a value. Active-path
tracking rejects cycles without rejecting a shared subtree used in two places.
No visitor retains input after a call; frozen mappings and tuples belong to one
evaluation and cannot be mutated by an encoder or a concurrent caller.
"""
from __future__ import annotations

import math
from types import MappingProxyType
from typing import Dict, List, Mapping, Sequence, Set, TypeVar, cast


ContentT = TypeVar("ContentT")


class _JsonTraversal:
    """A per-call traversal policy; active identities are recursion-local state."""

    # Select allocation policy once, rather than duplicating recursive algorithms.
    def __init__(self, *, materialize: bool, immutable: bool = False) -> None:
        self._materialize = materialize
        self._immutable = immutable
        self._ancestors: Set[int] = set()

    # Visit scalars directly and track container identity only along the active path.
    def visit(self, value: object) -> object:
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float) and math.isfinite(value):
            return value
        if not isinstance(value, (Mapping, Sequence)) or isinstance(value, (bytes, bytearray)):
            raise ValueError("JSON data contains an unsupported or non-finite value")
        identity = id(value)
        if identity in self._ancestors:
            raise ValueError("JSON data contains a reference cycle")
        self._ancestors.add(identity)
        try:
            if isinstance(value, Mapping):
                return self._mapping(value)
            return self._sequence(cast(Sequence[object], value))
        finally:
            self._ancestors.remove(identity)

    # Validate keys before descending; error messages must never disclose their values.
    def _mapping(self, source: Mapping[object, object]) -> object:
        output: Dict[str, object] = {}
        for key, child in source.items():
            if not isinstance(key, str):
                raise ValueError("JSON object keys must be strings")
            copied = self.visit(child)
            if self._materialize:
                output[key] = copied
        return MappingProxyType(output) if self._immutable else output

    # Normalize arbitrary JSON-compatible sequences to lists or immutable tuples.
    def _sequence(self, source: Sequence[object]) -> object:
        output: List[object] = []
        for child in source:
            copied = self.visit(child)
            if self._materialize:
                output.append(copied)
        return tuple(output) if self._immutable else output


# A document root excludes scalar numbers, booleans, and null; nested values may use them.
def is_content(value: object) -> bool:
    if not isinstance(value, (str, Mapping, Sequence)) or isinstance(value, (bytes, bytearray)):
        return False
    try:
        _JsonTraversal(materialize=False).visit(value)
    except ValueError:
        return False
    return True


# Copy in one checked pass so public values never retain caller-owned containers.
def clone_content(value: ContentT) -> ContentT:
    return cast(ContentT, _JsonTraversal(materialize=True).visit(value))


# Freeze the complete tree once; candidate probes may then share this owned snapshot.
def freeze_content(value: ContentT) -> ContentT:
    return cast(ContentT, _JsonTraversal(materialize=True, immutable=True).visit(value))
