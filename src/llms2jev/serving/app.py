"""Composition root for the standalone Ollama-backed HTTP service. Lifespan startup creates
the owned async client and evaluator; shutdown releases the client without stopping the
external daemon. Authentication and served-model identity belong here, while parsing and
evaluation remain reusable lower-layer components.
"""
from __future__ import annotations

from typing import Any, AsyncIterator, Dict, Optional

import hmac
from contextlib import asynccontextmanager

from ..application.service import AsyncLLM2Jev
from ..contracts import BinaryLabels, ModelIdentity
from ..runtime.ollama import AsyncOllamaRuntime
from ..runtime.ollama.configuration import client_options
from ..transport.http import register_systemone_route


# Compose routing, identity, authentication, and lifespan ownership without loading optional
# dependencies on import.
def create_app(
    *, model: str, ollama_host: str = "http://localhost:11434",
    served_model_name: Optional[str] = None, api_key: Optional[str] = None,
    timeout: float = 120.0, keep_alive: str = "5m",
    yes_label: str = "yes", no_label: str = "no",
) -> Any:
    """Compose an HTTP service; its lifespan owns only the Ollama client."""
    try:
        from fastapi import FastAPI
        from starlette.responses import JSONResponse
    except ImportError as error:
        raise ImportError("The System One server requires llms2jev[server]") from error
    ModelIdentity(name=model)
    BinaryLabels(yes=yes_label, no=no_label)
    client_options(ollama_host, timeout, keep_alive)
    identity = ModelIdentity(name=model if served_model_name is None else served_model_name)
    if api_key is not None and (not isinstance(api_key, str) or not api_key):
        raise ValueError("api_key must be a non-empty string when supplied")

    # Create the client once at startup and remove its borrowed evaluator before releasing the
    # resource at shutdown.
    @asynccontextmanager
    async def lifespan(app: Any) -> AsyncIterator[None]:
        async with AsyncOllamaRuntime(
            model, host=ollama_host, timeout=timeout, keep_alive=keep_alive,
            yes_label=yes_label, no_label=no_label,
        ) as runtime:
            app.state.systemone_evaluator = AsyncLLM2Jev(runtime=runtime, model_identity=identity)
            try:
                yield
            finally:
                del app.state.systemone_evaluator

    app = FastAPI(title="LLM2Jev", lifespan=lifespan)
    if api_key is not None:
        expected = f"Bearer {api_key}".encode("utf-8")

        # Check bearer credentials before route execution, using constant-time byte comparison for
        # the supplied secret.
        @app.middleware("http")
        async def authenticate(request: Any, call_next: Any) -> Any:
            supplied = request.headers.get("authorization", "").encode("utf-8")
            if not hmac.compare_digest(supplied, expected):
                return JSONResponse(
                    status_code=401, content={"detail": "Invalid API key"},
                    headers={"WWW-Authenticate": "Bearer"},
                )
            return await call_next(request)

    # Report process liveness only; do not disguise upstream model readiness as a successful
    # health response.
    @app.get("/health")
    async def health() -> Dict[str, str]:
        # Liveness only: scoring reports upstream model/server failures.
        return {"status": "ok"}

    # Publish the configured served identity, not a scan of models available on the upstream
    # daemon.
    @app.get("/v1/models")
    async def models() -> Dict[str, object]:
        return {"object": "list", "data": [{
            "id": identity.name, "object": "model", "owned_by": "ollama",
        }]}

    return register_systemone_route(app)
