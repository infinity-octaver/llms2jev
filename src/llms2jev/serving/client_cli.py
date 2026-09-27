"""Terminal composition for querying an existing decision service. Argument parsing and
file input belong here; wire validation and HTTP errors belong to the shared client.
Successful commands write one JSON object to stdout and failures use stderr plus exit 1.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import Any, Dict, List, Optional

from ..transport.client import ServiceEndpoint, ServiceError


# Give CLI and MCP processes the same connection flags and environment precedence.
def add_connection_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--url", default=os.environ.get("LLMS2JEV_URL", "http://127.0.0.1:30000"))
    parser.add_argument("--api-key", default=os.environ.get("LLMS2JEV_API_KEY"))
    parser.add_argument("--timeout", type=float, default=180.0)


# Hold the HTTP session for exactly one terminal invocation and dispatch its requested operation.
async def execute(args: argparse.Namespace, payload: object = None) -> Dict[str, Any]:
    endpoint = ServiceEndpoint(url=args.url, api_key=args.api_key, timeout=args.timeout)
    async with endpoint.connect() as client:
        if args.command == "evaluate":
            return await client.evaluate(payload)
        if args.command == "models":
            return await client.models()
        return await client.health()


# Parse input without echoing file contents, then produce machine-readable output or a safe error.
def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Query an existing LLM2Jev HTTP service.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("health", "models", "evaluate"):
        command = commands.add_parser(name)
        add_connection_arguments(command)
        if name == "evaluate":
            command.add_argument("--file", default="-", help="JSON request file; '-' reads stdin")
    args = parser.parse_args(argv)
    try:
        payload = None
        if args.command == "evaluate":
            if args.file == "-":
                payload = json.load(sys.stdin)
            else:
                with open(args.file, encoding="utf-8") as stream:
                    payload = json.load(stream)
        result = asyncio.run(execute(args, payload))
    except (OSError, UnicodeError, json.JSONDecodeError):
        parser.exit(1, "Unable to read a valid UTF-8 JSON request\n")
    except (ServiceError, ValueError, ImportError) as error:
        parser.exit(1, str(error) + "\n")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
