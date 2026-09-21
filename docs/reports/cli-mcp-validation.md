# CLI and MCP execution record

This record documents the 0.3.0.dev1 development validation preceding release 0.3.0.
Version 0.3.0 packages these entry points; 0.2.2 does not contain them.

## Executed path

```text
llm2jev evaluate ──────────────────┐
                                 ├─ HTTP bearer authentication ─ llm2jev-serve ─ Ollama
MCP Client ─ stdio child process ─┘
```

The installed development wheel was exercised with Python 3.12.7, MCP SDK 2.2.0,
and the local `llama3.2:1b` model. The service alias was `local-model`; the local
verification service used port 30322. The model weights were already present.
No remote inference API or synthetic runtime supplied the model outputs.

Input: [triage-request.json](../../examples/triage-request.json). The three tools
were discovered over stdio, and `evaluate_decisions` traversed the live HTTP service.
CLI and MCP returned identical decision payloads:

| Field | Observed result |
| --- | --- |
| Department | billing (incorrect; the delivery message should be shipping) |
| Shipping probability | 0.3348162891473107 |
| Billing probability | 0.3431441196802506 |
| Urgency expectation | 1.0433859411949178 |
| Delivery Noul | 0.7418983312850771 |
| Input tokens | 822 |
| Output tokens | 7 |

The raw CLI response and MCP structured result are retained in
[cli-mcp-local.json](cli-mcp-local.json). These are execution checks, not an accuracy
study or latency benchmark. The incorrect department prediction is retained.
MCP wraps the decision payload under `structured_content.result`.

## Reproduction

Follow the [English tutorial](../guides/cli-mcp.md), start the HTTP service and
configure its key, then run:

```bash
uv run --no-sync llm2jev health
uv run --no-sync llm2jev models
uv run --no-sync llm2jev evaluate --file examples/triage-request.json
uv run --no-sync python examples/mcp_evaluate.py --file examples/triage-request.json
```

The automated tests use no model downloads: HTTP MockTransport validates outbound
serialization, authentication, status/error privacy, and connection cleanup under
failure and cancellation. The MCP SDK client exercises tool discovery, result
wrapping, and privacy for invalid tool arguments over its in-memory protocol.
The separate example verifies actual stdio subprocess framing and real inference.

## Automated verification

Python 3.12 ran all 146 tests successfully, including the three MCP protocol cases.
Python 3.8 ran the same suite with three explicit MCP skips and all remaining
cases passing. Both interpreters passed recursive compile checks and mypy across
42 source modules. Wheel and source distribution passed Twine metadata validation.
The HTTP CLI also installed and executed from the built wheel on Python 3.8.
