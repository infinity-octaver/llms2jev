from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import TYPE_CHECKING, Any

from ..contracts import InvalidRequestError, ModelNotFoundError
from ..application.service import AsyncLLM2Jev
from .parsing import parse_request

if TYPE_CHECKING:
    from starlette.requests import Request
    from starlette.responses import Response


def register_systemone_route(app: Any, *, evaluator: AsyncLLM2Jev | None = None) -> Any:
    """Attach the route to an app whose lifespan supplies its evaluator."""
    if evaluator is not None and evaluator.model_identity is None:
        raise ValueError("HTTP evaluators require an explicit model_identity")
    try:
        from fastapi import HTTPException
        from fastapi.exceptions import RequestValidationError
        from fastapi.routing import APIRoute
    except ImportError as error:
        raise ImportError("The System One server requires llm2jev[server]") from error

    if evaluator is not None:
        app.state.systemone_evaluator = evaluator

    if any(getattr(route, "path", None) == "/v1/systemone" for route in app.routes):
        return app

    class SystemOneRoute(APIRoute):
        """Keep framework validation from echoing raw request bodies."""

        def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
            handler = super().get_route_handler()

            async def validated(request: Request) -> Response:
                try:
                    return await handler(request)
                except RequestValidationError:
                    raise HTTPException(
                        status_code=422, detail="Request body must be a valid JSON object",
                    ) from None

            return validated

    async def systemone(payload: dict[str, object]) -> dict[str, object]:
        try:
            request = parse_request(payload)
        except (TypeError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        service: AsyncLLM2Jev = app.state.systemone_evaluator
        if service.model_identity is None:
            raise RuntimeError("HTTP evaluators require an explicit model_identity")
        try:
            response = await service.evaluate(request)
        except ModelNotFoundError:
            raise HTTPException(status_code=404, detail="Requested model is not served") from None
        except InvalidRequestError:
            raise HTTPException(status_code=422, detail="Invalid evaluation request") from None
        except Exception:
            # Runtime exceptions may include rendered prompts or upstream bodies.
            # A handled error also prevents ASGI from logging their traceback.
            raise HTTPException(status_code=500, detail="Scoring failed") from None
        return response.to_dict()

    app.router.add_api_route(
        "/v1/systemone", systemone, methods=["POST"], route_class_override=SystemOneRoute,
    )
    return app
