from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ...contracts import BinaryScores, BinaryLabels, ChatPrompt, ModelIdentity
from ...core.response import Usage


class OllamaScoringError(RuntimeError):
    """Ollama did not provide a usable pair of next-token label logprobs."""


@dataclass(frozen=True, kw_only=True)
class _CandidateScore:
    probability: float
    usage: Usage


@dataclass(frozen=True, kw_only=True)
class OllamaScoring:
    """Shared wire policy; sync and async adapters own only HTTP execution."""

    identity: ModelIdentity
    labels: BinaryLabels
    keep_alive: str

    def prepare(self, prompts: Sequence[ChatPrompt]) -> tuple[dict[str, object], ...]:
        if not prompts:
            raise ValueError("prompts must not be empty")
        return tuple({
            "model": self.identity.name,
            "messages": [dict(message) for message in prompt],
            "stream": False,
            "think": False,
            "logprobs": True,
            "top_logprobs": 20,
            "keep_alive": self.keep_alive,
            "options": {"num_predict": 1, "temperature": 0, "repeat_penalty": 1},
        } for prompt in prompts)

    def decode(self, payload: object) -> _CandidateScore:
        if isinstance(payload, Mapping) and payload.get("error"):
            raise OllamaScoringError("Ollama reported a scoring failure")
        if not isinstance(payload, Mapping) or payload.get("done") is not True:
            raise OllamaScoringError("Ollama must return a completed non-streaming response")
        message = payload.get("message")
        if isinstance(message, Mapping) and message.get("thinking"):
            raise OllamaScoringError("Ollama must disable thinking for next-token scoring")
        positions = payload.get("logprobs")
        if not isinstance(positions, list) or len(positions) != 1:
            raise OllamaScoringError(
                "Ollama must return exactly one token's logprobs; use a model and "
                "server that support logprobs with thinking disabled"
            )
        position = positions[0]
        if not isinstance(position, Mapping) or not isinstance(position.get("top_logprobs"), list):
            raise OllamaScoringError("Ollama returned malformed top_logprobs")
        values: dict[str, float] = {}
        for row in position["top_logprobs"]:
            token, value = self._token_logprob(row)
            if token in values:
                raise OllamaScoringError("Ollama returned ambiguous duplicate token text")
            values[token] = value
        token, value = self._token_logprob(position)
        if token in values and values[token] != value:
            raise OllamaScoringError("Ollama returned inconsistent selected-token logprobs")
        values[token] = value
        missing = [label for label in (self.labels.yes, self.labels.no) if label not in values]
        if missing:
            raise OllamaScoringError(
                f"Ollama did not return both exact single-token labels; missing {missing!r} "
                "from the top 20 alternatives. Choose suitable labels/model; "
                "missing probability mass cannot be inferred."
            )
        yes, no = values[self.labels.yes], values[self.labels.no]
        maximum = max(yes, no)
        yes_mass, no_mass = math.exp(yes - maximum), math.exp(no - maximum)
        try:
            usage = Usage(
                input_tokens=payload.get("prompt_eval_count"),
                output_tokens=payload.get("eval_count"),
            )
        except (TypeError, ValueError) as error:
            raise OllamaScoringError("Ollama returned invalid token usage") from error
        if usage.output_tokens is not None and usage.output_tokens != 1:
            raise OllamaScoringError("Ollama must generate exactly one token per candidate")
        return _CandidateScore(probability=yes_mass / (yes_mass + no_mass), usage=usage)

    @staticmethod
    def _token_logprob(row: object) -> tuple[str, float]:
        if not isinstance(row, Mapping) or not isinstance(row.get("token"), str):
            raise OllamaScoringError("Ollama returned malformed token logprobs")
        value = row.get("logprob")
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value > 0):
            raise OllamaScoringError("Ollama logprobs must be finite nonpositive numbers")
        return row["token"], float(value)

    @staticmethod
    def assemble(scores: Sequence[_CandidateScore]) -> BinaryScores:
        def total(values: Sequence[int | None]) -> int | None:
            return None if any(value is None for value in values) else sum(
                value for value in values if value is not None
            )

        return BinaryScores(
            yes_probabilities=[score.probability for score in scores],
            usage=Usage(
                input_tokens=total([score.usage.input_tokens for score in scores]),
                output_tokens=total([score.usage.output_tokens for score in scores]),
            ),
        )

