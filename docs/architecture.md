# Architecture

LLM2Jev implements bounded decisions over supplied context. Applications provide the questions and own any downstream action. Model runtimes provide ordered binary scores. The decision layer compiles rules, snapshots each input, and assembles typed answers.

## Module ownership

| Boundary | Owns | Must not own |
| --- | --- | --- |
| `core/` | Domain validation and explicit wire serialization | Scoring, rendering, HTTP |
| `contracts.py` | Runtime ports and ordered score outputs | Runtime adapters |
| `inference/compilation/` | Rule validation and immutable candidate plans | Input state lifetime or runtime calls |
| `application/` | Shared service configuration, binding, preparation, execution | Network protocols or resource shutdown |
| `inference/prompt.py`, `normalization.py`, `assembler.py` | Rendering and mathematical policies | Model loading or HTTP parsing |
| `runtime/ollama/protocol.py` | Request/response semantics shared by both adapters | HTTP connections or event loops |
| `runtime/ollama/runtime.py` | Sync/async HTTP execution and client ownership | Rule compilation or answer assembly |
| `runtime/transformers/` | Local tensor scoring, model ownership, provider tokenization | HTTP or application services |
| `runtime/lifecycle.py` | Shared resource states and coordinated scoring/shutdown | Provider-specific loading or scoring |
| `transport/parsing.py` | JSON-to-domain conversion | Framework and runtime imports |
| `transport/http.py` | Route-level validation, error privacy, service invocation | Model/client construction |
| `serving/app.py` | App lifespan, dependency composition, authentication | Probability algorithms |
| `serving/cli.py` | CLI parsing and process startup | Request handling |

The synchronous and asynchronous services inherit one configuration and binding policy. Only the actual scoring call and stream consumption differ. Mathematical functions remain functions; stateful or configuration-owning boundaries use objects. Subpackages have one responsibility each, and relocated implementation modules are removed rather than forwarded through legacy aliases.

Tests mirror these boundaries. Recursive AST checks resolve relative and absolute imports, including imports in nested adapter packages, and enforce the dependency rules. The root package remains the deliberately composed public facade.

## Rule lifetime and evaluation lifetime

`LLM2Jev.bind(model=..., questions=...)` creates a `BoundEvaluator`. Binding validates executable rules and creates an immutable `QuestionPlan` without attaching a state or allocating model resources. Dynamic `evaluate(JevRequest)` uses the same binding path for a single request.

| Object | Ownership and responsibility |
| --- | --- |
| `QuestionPlan` | Immutable question groups and candidate specifications; reusable across states |
| `CandidateSpec` | Candidate value, question identity, objective, and condition; no copied state |
| `PreparedEvaluation` | One state snapshot, a question plan, model label, and rendered prompts for one execution |
| `EvaluationPipeline` | Shared prepare/finish logic with renderer, normalizer, and optional model identity |
| `BoundEvaluator` | A plan and synchronous execution configuration; borrows its runtime |
| `AsyncBoundEvaluator` | The same semantics with a native asynchronous scoring call |
| `BinaryScores` | Ordered probabilities and reported usage |

The state snapshot is recursively immutable and shared by the candidate views passed to renderers. Rendered prompts still include context per candidate. The design reduces retained Python copies; it does not eliminate prompt tokenization or model prefill work.

`PreparedEvaluation` belongs to `application/pipeline.py`: it retains the state and rendered messages for exactly one call. Compilation only knows reusable rules. Diagnostic representations omit rules, state, prompts, and arbitrary extension objects. See [content privacy](privacy.md) for the distinction between safe diagnostics and intentional serialization.

The assembler consumes the prepared plan, not the caller's request. Mutating source dictionaries while a runtime is awaiting results cannot change answer grouping or rubric descriptions. Public protocol containers keep their existing interfaces; internal snapshots establish execution isolation. Callers should not mutate data concurrently while binding or taking the initial snapshot.

## Dependency direction

```mermaid
flowchart TD
    serving --> transport
    serving --> application
    serving --> runtime
    transport --> application
    application --> inference
    application --> contracts
    inference --> contracts
    runtime --> contracts
    contracts --> core
```

Arrows indicate imports. Domain objects and JSON/probability utilities are shared leaves. Runtimes import scoring contracts and own model/client resources; they never import inference or application modules. The application receives a runtime through `BinaryRuntime` or `AsyncBinaryRuntime`, so deterministic tests and new providers use the same orchestration without an implementation dependency. The two built-in providers do not import each other.

HTTP parses wire requests, calls `AsyncLLM2Jev`, and maps known input/model errors. It has no runtime construction or selection logic. `serving` is the composition root: it selects a runtime, creates the application service, registers transport routes, and coordinates startup/shutdown.

Compiler and assembler operations remain functions. Configuration-owning and resource-owning objects are classes. No workflow scheduler, generic graph runtime, or model registry is required for the current workloads.

## Extension contracts

Existing third-party runtimes implement `score(*, model, prompts) -> BinaryScores`. Async runtimes expose the same signature as an async method. Both return one P(yes) per prompt in input order, conditioned on the two answer labels.

Built-in runtimes expose `labels: BinaryLabels` and `identity: ModelIdentity`. The default renderer uses the runtime's labels; an explicitly supplied default renderer with conflicting labels fails at binding. A custom renderer owns the semantic correctness of its prompt and must treat the supplied candidate and context as read-only.

`model_identity` is optional on the Python service to preserve existing request-label behavior. Supplying an identity validates names before scoring. Its aliases are explicit, not inferred from paths. HTTP always uses the served model identity. Model selection and weight loading remain runtime-construction concerns.

Binding captures the configured renderer/normalizer references. The built-in default renderer is immutable. User-provided extensions must keep their behavior stable during execution; the library does not attempt to clone arbitrary callables.

## Resource lifecycle

Owned runtimes use a thread lock (synchronous) or an asyncio lock (asynchronous), with explicit states:

```text
READY → CLOSING → CLOSED
           ↓
       CLOSE_FAILED → CLOSING
```

Scoring is serialized per runtime instance. Close waits for active scoring, rejects reentrant shutdown from an active operation, and becomes a no-op after successful closure. A shutdown exception leaves CLOSE_FAILED, rejects further scoring, and allows an explicit close retry. Context entry on a closed runtime fails.

`TransformersRuntime` releases its model reference; external references and allocator caches can outlive that reference. `OllamaRuntime` and `AsyncOllamaRuntime` close only their HTTP clients. The external Ollama daemon and model loading/retention remain outside their ownership. Evaluators do not close resources. Async scoring cancellation releases the operation lock and propagates through HTTP without shutting down the client.

The HTTP app creates its async runtime during lifespan startup and closes it on shutdown. Wire parsing and routing have no runtime dependency; `serving/app.py` supplies the evaluator. Authentication and served-model listing belong to that composition module; `serving/cli.py` only parses CLI arguments and launches the app.

Both Ollama adapters share one request/response policy: a single generated token, exact label logprobs, stable binary normalization, and strict response validation. Missing top-20 labels are errors. This is an explicit exception to Transformers’ zero-output-token prefill path, not a text-answer parsing path.

## Streaming and concurrency

`iter_evaluate` is ordered, lazy, and sequential. Async evaluators accept sync or async input iterables. Both stop at the first error. They do not retry, buffer an entire dataset, or allocate per-record usage from aggregate counters.

Independent async calls can share a runtime; the Ollama client serializes them without blocking the event loop. Preparation and tokenization are synchronous CPU work. Cross-request batching, token-budget admission, and partial-result batch contracts are not implemented.

## Public contracts

Applications inject execution with `runtime=`, encode candidates through `ProbeEncoder.encode(probe)` and `encoder=`, and configure probability policy through `distribution=`. Custom runtimes return `BinaryScores`. Rule compilation and score projection are internal; applications bind rules through the service.

Implementation modules were relocated to `runtime/transformers/runtime.py`, `runtime/ollama/`, `application/service.py`, and `contracts.py`; obsolete implementation modules were removed. Consumers should use public package exports rather than internal file paths.

Empty or single-option Choice objects can still be constructed and serialized, but binding/evaluation rejects them before scoring. Score rejects mappings and other unordered/non-sequence rubrics. JSON input rejects non-finite values. `to_json()` provides lossless machine output; `.json` retains its established rounded display behavior.

The [API reference](api.md) specifies call signatures. The [implementation plan](implementation-plan.md) separates delivered behavior from remaining workload evaluation.

## Tensor execution policy

Transformers uses right padding and reads each row's final real token. Actual tiny GPT-2 and Qwen2 tests verify that scores are independent of batch composition, including learned absolute positions.

Models that explicitly declare `logits_to_keep` project only the suffix beginning at the earliest row endpoint. A single unpadded record therefore projects one position, and variable-length batches retain every required endpoint. Models without that native capability require full logits. Both paths use the same label normalization, disable KV caching, and are checked for numerical equivalence. This reduces vocabulary projection work; it does not remove candidate prefills.
