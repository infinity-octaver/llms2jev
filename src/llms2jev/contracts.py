"""Model-independent ports connecting application execution to binary scorers. Ordered
scores, label pairs, identity metadata, and error categories cross this boundary; model
libraries and inference implementations do not. A runtime supplies evidence and measured
usage, never assembled application answers.
"""
from __future__ import annotations

from typing import Literal, Protocol, Sequence, Tuple, TypedDict

from dataclasses import dataclass, field

from .core.response import Usage
from .core.validation import model_name
from .utils.probability import support_values


class ChatMessage(TypedDict):
    role: Literal['system', 'user']
    content: str


ChatPrompt = Tuple[ChatMessage, ...]


@dataclass(frozen=True, init=False)
class BinaryLabels:
    """The two answer labels shared by a encoder and a scoring runtime."""

    yes: str = "yes"
    no: str = "no"

    # Construct an explicit pair of answer tokens; provider-specific tokenization is checked
    # later.
    def __init__(
        self,
        *,
        yes: str = 'yes',
        no: str = 'no',
    ) -> None:
        object.__setattr__(self, "yes", yes)
        object.__setattr__(self, "no", no)
        self.__post_init__()

    # Distinct nonblank labels are required to define two separate outcomes of the same
    # experiment.
    def __post_init__(self) -> None:
        if any(not isinstance(value, str) or not value.strip() for value in (self.yes, self.no)):
            raise ValueError("binary labels must be non-empty strings")
        if self.yes == self.no:
            raise ValueError("binary labels must be different")


@dataclass(frozen=True, init=False)
class ModelIdentity:
    """A loaded model and the explicit request names accepted for it."""

    name: str
    aliases: Sequence[str] = ()

    # Capture the loaded model name and accepted request aliases without implicitly routing
    # between models.
    def __init__(
        self,
        *,
        name: str,
        aliases: Sequence[str] = (),
    ) -> None:
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "aliases", aliases)
        self.__post_init__()

    # Detach alias storage and reject malformed names before any identity comparison is attempted.
    def __post_init__(self) -> None:
        model_name(self.name)
        if not isinstance(self.aliases, Sequence) or isinstance(self.aliases, (str, bytes)):
            raise ValueError("model aliases must be a sequence of names")
        aliases = tuple(self.aliases)
        if any(not isinstance(alias, str) or not alias.strip() for alias in aliases):
            raise ValueError("model aliases must be non-empty strings")
        object.__setattr__(self, "aliases", aliases)

    # Match only explicitly accepted names; the HTTP layer sanitizes this typed failure for public
    # responses.
    def validate(self, model: str) -> None:
        if model != self.name and model not in self.aliases:
            raise ModelNotFoundError(f"The model {model!r} does not exist")


class InvalidRequestError(ValueError):
    """Input cannot be evaluated; no scoring call has been made."""


class ModelNotFoundError(ValueError):
    """A request names a model outside an explicitly configured identity."""


@dataclass(frozen=True, init=False)
class BinaryScores:
    """One ordered P(yes) per prompt, conditional on the two labels."""

    yes_probabilities: Sequence[float]
    usage: Usage = field(default_factory=Usage)

    # Pair candidate-ordered support with measured usage, allowing unknown counters to remain
    # unknown.
    def __init__(
        self,
        *,
        yes_probabilities: Sequence[float],
        usage: Usage = Usage(),
    ) -> None:
        object.__setattr__(self, "yes_probabilities", yes_probabilities)
        object.__setattr__(self, "usage", usage)
        self.__post_init__()

    # Copy and validate independent supports without imposing categorical unit-mass normalization.
    def __post_init__(self) -> None:
        probabilities = support_values(self.yes_probabilities)
        if not isinstance(self.usage, Usage):
            raise ValueError("usage must be a Usage instance")
        object.__setattr__(self, "yes_probabilities", probabilities)


class BinaryRuntime(Protocol):
    # Implementations must return one label-conditioned support per prompt in the same order, or
    # raise.
    def score(self, *, model: str, prompts: Sequence[ChatPrompt]) -> BinaryScores:
        """Return next-token binary probabilities in input order."""


class AsyncBinaryRuntime(Protocol):
    # Awaitable implementations preserve ordering and cancellation; they return evidence rather
    # than answers.
    async def score(self, *, model: str, prompts: Sequence[ChatPrompt]) -> BinaryScores:
        """Await ordered binary scores without blocking the event loop."""
