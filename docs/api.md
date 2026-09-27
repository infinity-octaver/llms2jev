# Python API

## Design attribution

LLM2Jev’s public API design is inspired by [TypeSafe’s Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev). The `state` plus typed `questions` interface and the `Choice`, `Score`, and `Noul` vocabulary follow [TypeSafe’s published API primitives](https://docs.typesafe.ai/introduction). Credit for these interface concepts belongs to TypeSafe; they are not new primitives introduced by LLM2Jev.

This package implements those interface ideas through binary next-token scoring over existing models. Its normalization, rubric expectation, and concentration-based confidence are documented local semantics, not evidence of Jev model equivalence, calibrated confidence, or complete external API conformance. See [protocol semantics](concepts.md).

Import public types from `llms2jev`. Model packages are loaded only when a concrete runtime is constructed; importing the core API does not require torch, transformers, FastAPI, or httpx.

Use `LLM2Jev(runtime=...)` to inject model execution. Custom runtimes return `BinaryScores`; question/answer JSON contracts are defined in the API reference.

## Services

```text
LLM2Jev(
    *, runtime: BinaryRuntime,
    encoder: ProbeEncoder | None = None,
    distribution: DistributionPolicy = RelativeSupport(),
    model_identity: ModelIdentity | None = None,
)

engine.evaluate(request: JevRequest) -> JevResponse
engine.bind(*, model: str, questions: Mapping[str, Question]) -> BoundEvaluator
bound.evaluate(*, state: State) -> JevResponse
bound.iter_evaluate(states: Iterable[State]) -> Iterator[JevResponse]
```

`AsyncLLM2Jev` takes an `AsyncBinaryRuntime` and the same configuration. `bind()` is synchronous and returns `AsyncBoundEvaluator`. Its `evaluate()` is async. Its `iter_evaluate()` is an async iterator accepting either an `Iterable[State]` or `AsyncIterable[State]`.

Binding validates model names when an identity is supplied, checks executable question cardinality, and snapshots the questions. Changes to source question dictionaries or later service configuration do not replace that snapshot. A bound evaluator borrows its runtime; it has no close method. Use it only while the runtime is open.

Streams are sequential, lazy, ordered, and fail-fast. A bare string is rejected as a stream of states. An empty iterable yields no results. There is no automatic retry, cross-request batching, or synthesized usage attribution.

## Questions and responses

- `Choice(*, criteria, instructions=None)`: named candidate mapping, optional descriptions; evaluation requires at least two candidates.
- `Score(*, criteria, instructions=None)`: ordered sequence of 2–10 JSON descriptions.
- `Noul(*, instructions=None, criteria=None)`: optional true/false descriptions.
- `JevRequest(*, state, model, questions)`: the existing dynamic-request object.
- `JevResponse(*, model, answers, usage)`: typed answers and usage.

Use `response.choices`, `response.scores`, and `response.nouls` to access answers by type. `to_dict()` exports JSON-compatible containers. `to_json(indent=None)` serializes full-precision floats and rejects non-finite data. The `.json` property continues to format floats with two decimal places for display.

The `confidence` field is a concentration measure, not empirical correctness or a calibrated probability. Full formulas and wire examples are in [concepts.md](concepts.md).

## Runtimes

```python
class BinaryRuntime(Protocol):
    def score(
        self, *, model: str, prompts: Sequence[ChatPrompt],
    ) -> BinaryScores: ...

class AsyncBinaryRuntime(Protocol):
    async def score(
        self, *, model: str, prompts: Sequence[ChatPrompt],
    ) -> BinaryScores: ...
```

`BinaryScores(*, yes_probabilities, usage=Usage())` validates a non-empty sequence of finite [0, 1] values. The service checks that the count matches the plan. Usage counters can be `None` if unavailable.

| Runtime | Construction | Ownership |
| --- | --- | --- |
| `TransformersRuntime` | Local model path; optional device, dtype, batch size, label strings, thinking setting | Owns a model reference; supports context management and close |
| `OllamaRuntime` | Installed model name; host, timeout, label strings, keep_alive | Owns an HTTP client; context management and close |
| `AsyncOllamaRuntime` | Same configuration as OllamaRuntime | Owns an async HTTP client; async context management and aclose |

Built-in runtimes expose `labels` and `identity`. For strict Python model-name validation, pass `model_identity=runtime.identity` to the service, or use `ModelIdentity(name=..., aliases=(... ,))`. Without that option the existing Python request-label behavior is preserved. Ollama always sends its configured model to the daemon, even when the service accepts a display alias.

Ollama defaults: `host="http://localhost:11434"`, `timeout=120.0`, `yes_label="yes"`, `no_label="no"`, `keep_alive="5m"`. It requests one token and top-20 logprobs with thinking disabled. Both exact labels must be present at the first token position; unsupported/missing/malformed scores raise `OllamaScoringError` (RuntimeError). Generated answer text is ignored. Token usage reflects the one-token requests. HTTP/network errors propagate without retries or probability substitution. Clients never own or stop the daemon.

Calls are serialized per runtime instance. Closing waits for active scoring; failed/cancelled shutdown blocks further work until close is retried. Cancelling async scoring leaves the client open.

Custom runtimes implement only the matching `score` protocol. They need not inherit a concrete runtime or implement the built-in lifecycle classes. `BinaryScores` is a provider-independent value in `contracts.py`; services do not import concrete providers. The caller owns the injected runtime, including shutdown.

## Probe encoding and evidence policies

`ProbeEncoder.encode(probe: CandidateProbe) -> ChatPrompt` is the rendering extension interface. Pass an encoder with `LLM2Jev(runtime=runtime, encoder=...)`. During evaluation, context and nested criterion data are read-only snapshots. Encoders return messages without mutating the probe. Standalone `CandidateProbe` construction makes defensive copies of its content.

`StructuredProbeEncoder(*, labels=BinaryLabels())` is immutable. `BinaryLabels(*, yes="yes", no="no")` requires distinct non-empty strings. The default encoder adopts built-in runtime labels. Explicit encoder/runtime disagreement raises ValueError during binding. Custom encoders are responsible for matching their instructions to the scoring labels.

`DistributionPolicy` is a callable over a sequence of probabilities. Supply it through `distribution=...`; its output must preserve count, contain finite [0, 1] values, and sum to one. The default `RelativeSupport()` divides support by its sum and maps an all-zero vector to uniform mass. It is used for Choice, Score, and Noul with non-empty criteria.

Rule compilation and score projection are internal application collaborators. Use `bind()` or `evaluate()` rather than constructing a second low-level request/task pipeline. See the [API and packaging decision](decisions/evidence-api.md) for interface ownership.

## Errors

| Error | Meaning | HTTP mapping |
| --- | --- | --- |
| `InvalidRequestError` (ValueError) | Input failed execution-boundary validation before scoring | 422 |
| `ModelNotFoundError` (ValueError) | An explicit identity rejected a model name | 404 |
| `OllamaScoringError` | Missing exact labels, unsupported logprobs, or invalid Ollama scores | Server error |
| Runtime/output errors | Scoring failure, invalid output, or incompatible extension | Server error |
| RuntimeError after close | An owned runtime is not READY | Server error |

Public protocol constructors retain their ValueError/TypeError validation behavior. The HTTP parser translates those input errors separately; it does not broadly translate runtime ValueError into 422.

The System One route returns fixed error details for framework validation, model lookup, and evaluation failures. It does not echo submitted bodies or runtime exception messages, including under ASGI debug mode. Python callers continue to receive native exceptions. Object representations omit application rules and state; explicit serialization retains the documented fields. See [content privacy](privacy.md).
