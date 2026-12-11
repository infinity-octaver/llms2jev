"""Translate process arguments and environment configuration into a service application.
This entry point owns startup only; it does not implement routes, model loading, or
scoring policy. Optional server dependencies are loaded when the command actually starts
a server.
"""
from __future__ import annotations

from typing import List, Optional

import argparse
import os

from .app import create_app


# Resolve CLI and environment settings once, then delegate application ownership and serving to
# their components.
def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Serve Jev-style decisions using Ollama.")
    parser.add_argument("--model", required=True, help="Model already installed in Ollama")
    parser.add_argument("--ollama-host", default="http://localhost:11434")
    parser.add_argument("--served-model-name")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--timeout", type=float, default=120.0)
    # Ollama duration for how long the model stays loaded after each request. A negative value
    # such as "-1m" keeps it loaded; pass it as --keep-alive=-1m so it is not read as an option.
    parser.add_argument("--keep-alive", default="5m")
    parser.add_argument("--yes-label", default="yes")
    parser.add_argument("--no-label", default="no")
    parser.add_argument("--api-key", default=os.environ.get("LLMS2JEV_API_KEY"))
    args = parser.parse_args(argv)
    try:
        import uvicorn
    except ImportError as error:
        raise ImportError("The System One server requires llms2jev[server]") from error
    app = create_app(
        model=args.model, ollama_host=args.ollama_host,
        served_model_name=args.served_model_name, api_key=args.api_key, timeout=args.timeout,
        keep_alive=args.keep_alive, yes_label=args.yes_label, no_label=args.no_label,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
