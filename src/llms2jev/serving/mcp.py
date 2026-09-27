"""Stdio MCP composition over the same HTTP client used by terminal commands. The process
owns one outbound session; tools borrow it and never load models. MCP is optional and
requires Python 3.10+, while importing the core library remains compatible with 3.8.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from typing import Any, Awaitable, Dict, List, Optional

from ..contracts import ModelIdentity
from ..transport.client import DecisionClient, ServiceEndpoint, ServiceError
from .client_cli import add_connection_arguments


# Register bounded service tools on a borrowed client; model selection belongs to configuration.
def create_mcp(client: DecisionClient, *, model: str) -> Any:
    ModelIdentity(name=model)
    try:
        from mcp.server import MCPServer
        from mcp.server.mcpserver.exceptions import ToolError
        from pydantic import ValidationError
    except ImportError:
        raise ImportError("MCP requires Python 3.10+ and llms2jev[mcp] (MCP SDK 2.x)") from None
    class PrivateMCPServer(MCPServer):
        """Keep SDK argument-validation errors from echoing supplied state or rules."""

        # Sanitize at the protocol boundary before SDK logging or result conversion sees the error.
        async def call_tool(self, name: str, arguments: Dict[str, Any], context: Any = None) -> Any:
            try:
                return await super().call_tool(name, arguments, context)
            except ToolError as error:
                if isinstance(error.__cause__, ValidationError):
                    raise ToolError("Invalid tool arguments; check the tool input schema") from None
                raise

    server = PrivateMCPServer("LLM2Jev", log_level="WARNING", instructions="Evaluate local typed decisions; probabilities are not calibrated correctness.")

    # Translate anticipated service failures once while preserving cancellation semantics.
    async def tool_result(operation: Awaitable[Dict[str, Any]]) -> Dict[str, Any]:
        try:
            return await operation
        except ServiceError as error:
            raise ToolError(str(error)) from None

    # Report process liveness without promising model readiness or triggering model execution.
    @server.tool()
    async def service_health() -> Dict[str, Any]:
        """Check LLM2Jev service liveness, not model readiness."""
        return await tool_result(client.health())

    # Discover the aliases clients may request without exposing upstream daemon configuration.
    @server.tool()
    async def list_models() -> Dict[str, Any]:
        """List models advertised by the LLM2Jev decision service."""
        return await tool_result(client.models())

    # Preserve JSON state and rule definitions; the shared wire parser validates their semantics.
    @server.tool()
    async def evaluate_decisions(state: Any, questions: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate Choice, Score, and Noul questions against JSON state.

        Return answers and actual token usage. This tool performs no business
        actions; probabilities and confidence do not establish correctness.
        """
        return await tool_result(client.evaluate({"state": state, "model": model, "questions": questions}))

    return server


# Keep the session alive for all stdio calls and release it when the MCP connection closes.
async def serve(endpoint: ServiceEndpoint, *, model: str) -> None:
    async with endpoint.connect() as client:
        await create_mcp(client, model=model).run_stdio_async()


# Require a supported SDK interpreter before startup and leave stdout exclusively to MCP framing.
def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Expose an LLM2Jev HTTP service through stdio MCP.")
    add_connection_arguments(parser)
    parser.add_argument("--model", default=os.environ.get("LLMS2JEV_MODEL", "local-model"))
    args = parser.parse_args(argv)
    if sys.version_info < (3, 10):
        parser.exit(1, "MCP requires Python 3.10+; core and HTTP CLI support Python 3.8\n")
    try:
        endpoint = ServiceEndpoint(url=args.url, api_key=args.api_key, timeout=args.timeout)
        asyncio.run(serve(endpoint, model=args.model))
    except (ValueError, ImportError) as error:
        parser.exit(1, str(error) + "\n")


if __name__ == "__main__":
    main()
