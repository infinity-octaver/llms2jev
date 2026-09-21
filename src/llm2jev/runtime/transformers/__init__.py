"""Transformers provider facade exposes the locally owned tensor runtime. Optional model
libraries are imported by construction, never by this namespace alone.
"""

from .runtime import TransformersRuntime

__all__ = ["TransformersRuntime"]
