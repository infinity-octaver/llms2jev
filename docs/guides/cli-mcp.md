# CLI and MCP: installation, first decisions, and client integration

This guide targets **LLM2Jev 0.4.0**, including the HTTP client commands and stdio MCP tools.

## 1. Install the package and examples

The PyPI distribution is `llms2jev`; imports and CLI names remain `llms2jev`.
If the old distribution is installed, run `python -m pip uninstall llms2jev` first
to avoid two distributions owning the same files. Historical run records retain
the package names and versions actually measured.

Use Python 3.12 and uv for the complete walkthrough below. MCP is an optional
dependency; the core library can be installed without it.

Install the released commands in your Python environment:

```bash
python -m pip install 'llms2jev[server,mcp]==0.4.0'
llms2jev --help
llms2jev-mcp --help
```

For the complete walkthrough with request files and client examples, use the tagged source:

```bash
git clone --branch v0.4.0 https://github.com/Qingbolan/llms2jev-releases.git
cd llms2jev-releases
uv sync --python 3.12 --extra server --extra mcp --group dev
uv run --no-sync llms2jev --help
uv run --no-sync llms2jev-serve --help
uv run --no-sync llms2jev-mcp --help
```

| Command | Responsibility |
| --- | --- |
| `llms2jev-serve` | Start the Ollama-backed HTTP decision service |
| `llms2jev health` | Check whether the service process responds |
| `llms2jev models` | List model aliases advertised by that service |
| `llms2jev evaluate` | Read JSON from a file or stdin and print a decision response |
| `llms2jev-mcp` | Expose three stdio MCP tools backed by an existing HTTP service |

For an HTTP client alone, install the source package's `client` extra. For MCP,
use the environment above; the SDK requires Python 3.10 or newer.

## 2. Prepare the model and service

Install [Ollama](https://ollama.com/). In terminal A, start its daemon unless an
existing Ollama process or desktop application already provides it:

```bash
ollama serve
```

In another terminal, download the example model if it is not already installed:

```bash
ollama pull llama3.2:1b
ollama list
```

In terminal B, enter the repository and start the decision service:

```bash
export LLMS2JEV_API_KEY='local-demo-key-change-me'
uv run --no-sync llms2jev-serve \
  --model llama3.2:1b \
  --served-model-name local-model \
  --ollama-host http://127.0.0.1:11434 \
  --host 127.0.0.1 \
  --port 30000
```

`llama3.2:1b` is the actual Ollama model; `local-model` is its public service alias.
The service does not start Ollama or download weights. The key authenticates local
HTTP requests and is unrelated to PyPI. When configured, it also protects health
and model-list endpoints.

## 3. Run your first CLI evaluation

In terminal C, enter the repository and configure matching credentials. Environment
variables do not automatically propagate between independent terminals:

```bash
export LLMS2JEV_API_KEY='local-demo-key-change-me'
export LLMS2JEV_URL='http://127.0.0.1:30000'
uv run --no-sync llms2jev health
uv run --no-sync llms2jev models
uv run --no-sync llms2jev evaluate --file examples/triage-request.json > result.json
python3 -m json.tool result.json
```

A health response of `{"status":"ok"}` establishes process liveness only. A
successful `evaluate` request checks the model, label configuration, and inference
path as well.

The request file contains a delivery message and three questions: department
Choice, urgency Score, and delivery Noul. These require 3 + 3 + 1 = 7 candidate
evaluations. The responses are actual model outputs, not guaranteed correct labels.

The CLI also accepts a pipe:

```bash
cat examples/triage-request.json | uv run --no-sync llms2jev evaluate
```

Successful commands print one JSON object to stdout. Failures write an error to
stderr and exit with status 1; command-argument errors exit with status 2. Scripts
must check the exit status rather than treating missing output as a negative answer.

### HTTP client flags

Place connection flags after the subcommand, for example
`llms2jev models --url http://127.0.0.1:31000`.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--url` | `LLMS2JEV_URL` or `http://127.0.0.1:30000` | Decision service URL; deployment path prefixes are supported |
| `--api-key` | `LLMS2JEV_API_KEY` | Explicit flags override the environment |
| `--timeout` | `180` | HTTP operation timeout in seconds |
| `evaluate --file` | `-` | UTF-8 JSON file; `-` reads stdin |

URLs cannot contain embedded credentials, query parameters, or fragments. Redirects
are not followed. The client accesses the configured decision service, not Ollama's
complete API.

### Model service flags

| Flag | Default | Meaning |
| --- | --- | --- |
| `--model` | Required | An installed Ollama model |
| `--served-model-name` | Actual model name | Public model alias |
| `--ollama-host` | `http://localhost:11434` | Ollama endpoint |
| `--host` / `--port` | `127.0.0.1` / `30000` | Service listening address |
| `--timeout` | `120` | Upstream Ollama request timeout in seconds |
| `--yes-label` / `--no-label` | `yes` / `no` | Exact token labels |
| `--api-key` | `LLMS2JEV_API_KEY` | Service authentication; never forwarded to Ollama |

The client timeout covers the whole evaluation request; the service timeout applies
to upstream requests. With many candidates, measure the workload and increase the
client timeout accordingly. These settings do not cover identical work.

## 4. Use HTTP directly

The CLI and ordinary HTTP clients use the same protocol:

```bash
curl --fail-with-body "$LLMS2JEV_URL/v1/systemone" \
  -H "Authorization: Bearer $LLMS2JEV_API_KEY" \
  -H 'Content-Type: application/json' \
  --data-binary @examples/triage-request.json
```

Each named member of `questions` specifies `type`, `instructions`, and any required
`criteria`. Question names identify result fields.

| Question | Criteria | Result to consume |
| --- | --- | --- |
| Choice | Object mapping option names to descriptions | `answers.department.choice` and `probabilities` |
| Score | Ordered list of rubric levels | `answers.urgency.score` and `probabilities` |
| Noul | Instructions alone, or explicit true/false conditions | `answers.delivery.noul` |

Score is the expected equally spaced rubric index, starting at zero. Choice/Score
confidence measures distribution concentration, not calibrated correctness. The
application owns thresholds, review, and business actions. See [wire semantics](../concepts.md).

## 5. Connect an MCP client

```text
MCP client → stdio → llms2jev-mcp → HTTP → llms2jev-serve → Ollama
```

The MCP process owns one HTTP session shared by its tools and closes it on exit.
It does not load models, start the HTTP service, or download weights. Standard
input/output carry protocol messages; application logging must not write to stdout.

| MCP tool | Input | Result |
| --- | --- | --- |
| `service_health` | None | Service liveness, not model readiness |
| `list_models` | None | Service model list |
| `evaluate_decisions` | `state` and `questions` | Decisions and actual token usage |

State can be text, a JSON object, or an array. Model identity is fixed at bridge
startup rather than selected by individual tool calls. MCP SDK 2.x wraps this
project's dictionary return values under **`structured_content.result`**. Its
`answers` match the CLI JSON response. Failed tools return `is_error=true`, without
fabricated probabilities or guessing retries.

### Verify the protocol from a terminal

Keep terminals A and B running, then execute in terminal C:

```bash
uv run --no-sync python examples/mcp_evaluate.py \
  --url http://127.0.0.1:30000 \
  --file examples/triage-request.json
```

The example launches a real stdio child process using the current interpreter,
performs the MCP handshake, discovers tools, and invokes evaluation. It prints
the tool names and structured result. This checks the full protocol path, beyond
what `llms2jev-mcp --help` can verify.

Running `uv run --no-sync llms2jev-mcp --model local-model` directly waits for protocol
input. It is not an interactive chat terminal; normally an MCP host launches it.

### Client configuration

For hosts supporting an `mcpServers` configuration object, use this template.
Replace the command with the absolute path to `.venv/bin/llms2jev-mcp` in your source
environment; GUI applications may not inherit your shell PATH.

```json
{
  "mcpServers": {
    "llms2jev": {
      "command": "/absolute/path/llms2jev-releases/.venv/bin/llms2jev-mcp",
      "args": ["--url", "http://127.0.0.1:30000", "--model", "local-model"],
      "env": {"LLMS2JEV_API_KEY": "local-demo-key-change-me"}
    }
  }
}
```

Configuration locations differ between hosts; this template does not imply a
universal configuration file. The MCP command accepts `--url`, `--api-key`,
`--timeout`, and `--model`. Model defaults to `LLMS2JEV_MODEL`, or `local-model` when
unset. Only stdio is exposed; this change does not add a public MCP HTTP listener.

An example instruction to your assistant:

> Call evaluate_decisions to check whether “My package has not arrived.” describes
> a delivery issue. Use a Noul question named delivery with instructions “Is this
> a delivery issue?”. Show the probability and token usage; take no business action.

The implementation uses [MCP Python SDK 2.x](https://github.com/modelcontextprotocol/python-sdk)
with the constraint `mcp>=2.2,<3`. The earlier conversational tutorial's temporary
v1 FastMCP bridge is superseded by this command. Do not install `<2` for this implementation.

## 6. Troubleshooting and execution limits

| Symptom | Check |
| --- | --- |
| New command missing | Upgrade to 0.4.0 with the required extras, then check the active environment |
| 401 | CLI/MCP credentials must match the service key |
| 404 | The request model must match served-model-name |
| 422 or Invalid decision request | Check fields, question types, criteria, and JSON value types |
| 500 / Scoring failed | Check Ollama connectivity, model availability, exact labels, and execution failures |
| MCP Python-version error | Install the mcp extra with Python 3.10+ |
| MCP tools not discovered | Check executable path, dependencies, and host logs; run the stdio example first |
| Timeout | Reduce candidate count, measure one request, then set workload-appropriate timeouts |
| Well-formed but incorrect answer | Evaluate models, prompts, and thresholds on labeled data |

Ollama requests one generated token per candidate to obtain label logprobs; this
path is not zero-generation. Label matching preserves case and whitespace, and
missing either label causes an explicit failure. Candidate prefixes are not cached.
MCP integration does not establish better model quality or a universal speedup.
See the [actual execution record](../reports/cli-mcp-validation.md).
