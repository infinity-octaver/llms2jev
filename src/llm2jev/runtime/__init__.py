"""Runtime facade exposes independent provider adapters implementing shared scoring ports.
Importing the facade does not load optional tensor or networking packages.
"""

from ..contracts import AsyncBinaryRuntime, BinaryRuntime, BinaryScores
from .ollama import AsyncOllamaRuntime, OllamaRuntime, OllamaScoringError
from .transformers import TransformersRuntime

__all__ = [
    "AsyncBinaryRuntime",
    "BinaryRuntime",
    "BinaryScores",
    "AsyncOllamaRuntime",
    "OllamaRuntime",
    "OllamaScoringError",
    "TransformersRuntime",
]
