# Ollama and asynchronous evaluation

Use a running [Ollama](https://ollama.com/) server with a locally installed model that supports [chat logprobs](https://docs.ollama.com/api/chat):

```bash
uv sync --extra ollama --group dev
ollama serve
# In another terminal, if the model is not installed:
ollama pull llama3.2:1b
uv run --extra ollama python examples/ollama_inference.py --model llama3.2:1b
```

```python
from llms2jev import LLM2Jev, Noul, OllamaRuntime

with OllamaRuntime("llama3.2:1b") as runtime:
    check = LLM2Jev(runtime=runtime, model_identity=runtime.identity).bind(
        model="llama3.2:1b",
        questions={"delivery": Noul(instructions="Is this a delivery issue?")},
    )
    response = check.evaluate(state="My package has not arrived.")
    print(response.to_json(indent=2))
```

Ollama exposes output-token logprobs, not a zero-token scoring endpoint. Each candidate therefore requests one token with thinking disabled, then normalizes the exact `yes` and `no` token logprobs from that position. This preserves binary scoring but is **not strictly prefill-only**. `usage.output_tokens` reports the actual generated count instead of zero. Candidates execute sequentially; there is no batch API or throughput claim.

The API returns at most 20 alternatives. Both labels must appear as complete, exact single tokens in those alternatives or the selected token. Missing labels, unsupported logprobs, thinking output, and malformed responses raise `OllamaScoringError`; the adapter never substitutes a generated yes/no answer or an estimated probability. Label matching preserves case and whitespace. Use `yes_label` / `no_label` in Python, or `--yes-label` / `--no-label` in the example and server, for a model's evaluated label pair. Defaults are `yes` / `no`; different models and prompts need their own validation. The adapter does not automatically pull models.

`OllamaRuntime` owns its HTTP client. `close()` releases connections without stopping the daemon or explicitly unloading a model; `keep_alive="5m"` controls the daemon's retention policy. `host` defaults to `http://localhost:11434`, and `timeout` to 120 seconds. As with Transformers, the configured model is fixed; Python services optionally validate request names through `model_identity`.

For native asynchronous evaluation:

```python
from llms2jev import AsyncLLM2Jev, AsyncOllamaRuntime, Noul

async def evaluate_message(text):
    async with AsyncOllamaRuntime("llama3.2:1b") as runtime:
        check = AsyncLLM2Jev(runtime=runtime, model_identity=runtime.identity).bind(
            model="llama3.2:1b",
            questions={"delivery": Noul(instructions="Is this a delivery issue?")},
        )
        return await check.evaluate(state=text)
```

`AsyncLLM2Jev.bind()` returns an `AsyncBoundEvaluator`. Await `evaluate(state=...)`, or consume `iter_evaluate()` with `async for`; inputs may be synchronous or asynchronous iterables. An async runtime serializes calls with an async lock, and `aclose()` waits for active scoring. Cancellation propagates to the pending HTTP request and leaves the client usable. The application owns runtime lifetime; evaluators borrow it.

The default renderer adopts each built-in runtime's `BinaryLabels`. An explicitly supplied default renderer with different labels is rejected. Custom renderers retain their `encode(CandidateProbe)` interface and own their label instructions.
