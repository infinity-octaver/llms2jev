"""Exercise the installed MCP entry point through an actual stdio child process. The
example discovers tools and submits a JSON record to a separately running HTTP service.
It prints SDK structured results without inventing model outputs or timings.
"""
import argparse
import asyncio
import json
import os
import sys


# Launch the bridge with this interpreter so its installed package and SDK match the client.
async def evaluate(args):
    from mcp import Client, StdioServerParameters
    with open(args.file, encoding="utf-8") as stream:
        request = json.load(stream)
    environment = {}
    if "LLMS2JEV_API_KEY" in os.environ:
        environment["LLMS2JEV_API_KEY"] = os.environ["LLMS2JEV_API_KEY"]
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "llms2jev.serving.mcp", "--url", args.url, "--model", request["model"]],
        env=environment,
    )
    async with Client(server, read_timeout_seconds=240) as client:
        discovered = await client.list_tools()
        result = await client.call_tool("evaluate_decisions", {
            "state": request["state"], "questions": request["questions"],
        })
        if result.is_error:
            raise RuntimeError("MCP evaluation failed; check the service and model configuration")
        print(json.dumps({
            "tools": [tool.name for tool in discovered.tools],
            "structured_content": result.structured_content,
        }, ensure_ascii=False, indent=2))


# Keep environment and input selection explicit; the HTTP service must already be running.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("LLMS2JEV_URL", "http://127.0.0.1:30000"))
    parser.add_argument("--file", required=True)
    args = parser.parse_args()
    asyncio.run(evaluate(args))


if __name__ == "__main__":
    main()
