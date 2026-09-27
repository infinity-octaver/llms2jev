"""Translate binary label and chat contracts into tokenizer operations.

A score compares exactly two next-token coordinates. Multi-token labels have no
well-defined probability under that contract and fail before model loading.
Chat rendering appends the assistant prefix but performs no generation; tensor
batch construction and device ownership remain in the runtime.
"""
from __future__ import annotations

from typing import Any

from ...contracts import ChatPrompt


# Resolve one vocabulary coordinate without printing token IDs or private tokenizer output.
def resolve_label_token(tokenizer: Any, label: str, field: str) -> int:
    encoded = tuple(tokenizer.encode(label, add_special_tokens=False))
    if len(encoded) == 1:
        coordinate = encoded[0]
        if isinstance(coordinate, int) and not isinstance(coordinate, bool) and coordinate >= 0:
            return coordinate
    raise ValueError(f"{field} requires exactly one token with a valid vocabulary index")


# The generation prefix places the next prediction at the answer label, with thinking policy explicit.
def render_generation_prefix(tokenizer: Any, prompt: ChatPrompt, *, enable_thinking: bool) -> str:
    options = dict(tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    return tokenizer.apply_chat_template(list(prompt), **options)
