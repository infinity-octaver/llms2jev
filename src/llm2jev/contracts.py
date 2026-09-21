from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, TypeAlias, TypedDict

from .core.response import Usage
from .utils.probability import validate_probabilities


class ChatMessage(TypedDict):
    role: Literal["system", "user"]
    content: str


ChatPrompt: TypeAlias = tuple[ChatMessage, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class BinaryLabels:
    """The two answer labels shared by a renderer and a scoring runtime."""

    yes: str = "yes"
    no: str = "no"

    def __post_init__(self) -> None:
        if any(not isinstance(value, str) or not value.strip() for value in (self.yes, self.no)):
            raise ValueError("binary labels must be non-empty strings")
        if self.yes == self.no:
            raise ValueError("binary labels must be different")


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelIdentity:
    """A loaded model and the explicit request names accepted for it."""

    name: str
    aliases: Sequence[str] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("model name must be a non-empty string")
        if not isinstance(self.aliases, Sequence) or isinstance(self.aliases, (str, bytes)):
            raise ValueError("model aliases must be a sequence of names")
        aliases = tuple(self.aliases)
        if any(not isinstance(alias, str) or not alias.strip() for alias in aliases):
            raise ValueError("model aliases must be non-empty strings")
        object.__setattr__(self, "aliases", aliases)

    def validate(self, model: str) -> None:
        if model != self.name and model not in self.aliases:
            raise ModelNotFoundError(f"The model {model!r} does not exist")


class InvalidRequestError(ValueError):
    """Input cannot be evaluated; no scoring call has been made."""


class ModelNotFoundError(ValueError):
    """A request names a model outside an explicitly configured identity."""


@dataclass(frozen=True, slots=True, kw_only=True)
class BinaryScores:
    """One ordered P(yes) per prompt, conditional on the two labels."""

    yes_probabilities: Sequence[float]
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self) -> None:
        probabilities = validate_probabilities(self.yes_probabilities)
        if not isinstance(self.usage, Usage):
            raise ValueError("usage must be a Usage instance")
        object.__setattr__(self, "yes_probabilities", probabilities)


class BinaryRuntime(Protocol):
    def score(self, *, model: str, prompts: Sequence[ChatPrompt]) -> BinaryScores:
        """Return next-token binary probabilities in input order."""


class AsyncBinaryRuntime(Protocol):
    async def score(self, *, model: str, prompts: Sequence[ChatPrompt]) -> BinaryScores:
        """Await ordered binary scores without blocking the event loop."""
