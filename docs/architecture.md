# Architecture

LLM2Jev implements bounded decisions over supplied context. Applications provide the questions and own any downstream action. Model runtimes provide ordered binary scores. The decision layer compiles rules, snapshots each input, and assembles typed answers.

## Module ownership

| Boundary | Owns | Must not own |
| --- | --- | --- |
| `core/` | Domain validation and explicit wire serialization | Scoring, rendering, HTTP |
| `core/validation.py` | Checked document ownership, model names, typed envelope membership | Model execution, HTTP errors |
| `contracts.py` | Runtime ports and ordered score outputs | Runtime adapters |
| `inference/compilation/` | Rule validation and immutable candidate plans | Input state lifetime or runtime calls |
| `application/` | Shared service configuration, binding, preparation, execution | Network protocols or resource shutdown |
| `inference/encoding.py`, `distribution.py`, `projection.py` | Rendering and mathematical policies | Model loading or HTTP parsing |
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

`LLM2Jev.bind(model=..., questions=...)` creates a `BoundEvaluator`. Binding validates executable rules and creates an immutable `DecisionPlan` without attaching a state or allocating model resources. Dynamic `evaluate(JevRequest)` uses the same binding path for a single request.

| Object | Ownership and responsibility |
| --- | --- |
| `RuleCompiler` | Validates executable rules and creates reusable decision plans |
| `CandidateProbe` | Read-only candidate and state view supplied to an encoder |
| `DecisionProjector` | Maps ordered scores into typed answers using a captured distribution policy |
| `DecisionPlan` | Immutable question groups and candidate specifications; reusable across states |
| `CriterionSpec` | Candidate value, question identity, objective, and condition; no copied state |
| `PreparedEvaluation` | One state snapshot, a decision plan, model label, and rendered prompts for one execution |
| `EvaluationPipeline` | Shared prepare/finish logic with an encoder, a decision projector, and optional model identity |
| `BoundEvaluator` | A plan and synchronous execution configuration; borrows its runtime |
| `AsyncBoundEvaluator` | The same semantics with a native asynchronous scoring call |
| `BinaryScores` | Ordered probabilities and reported usage |

The state snapshot is recursively immutable and shared by the candidate views passed to encoders. Rendered prompts still include context per candidate. The design reduces retained Python copies; it does not eliminate prompt tokenization or model prefill work.

`PreparedEvaluation` belongs to `application/pipeline.py`: it retains the state and rendered messages for exactly one call. Compilation only knows reusable rules. Diagnostic representations omit rules, state, prompts, and arbitrary extension objects. See [content privacy](privacy.md) for the distinction between safe diagnostics and intentional serialization.

The decision projector consumes the prepared plan, not the caller's request. Mutating source dictionaries while a runtime is awaiting results cannot change answer grouping or rubric descriptions. Public protocol containers keep their existing interfaces; internal snapshots establish execution isolation. Callers should not mutate data concurrently while binding or taking the initial snapshot.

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

A service owns its RuleCompiler; a bound pipeline captures a DecisionProjector and its distribution policy. Compilation happens once per binding, and projection consumes that captured plan without recompiling caller-owned input. No workflow scheduler, generic graph runtime, or model registry is required for the current workloads.

## Extension contracts

Existing third-party runtimes implement `score(*, model, prompts) -> BinaryScores`. Async runtimes expose the same signature as an async method. Both return one P(yes) per prompt in input order, conditioned on the two answer labels.

Built-in runtimes expose `labels: BinaryLabels` and `identity: ModelIdentity`. The default encoder uses the runtime's labels; an explicitly supplied StructuredProbeEncoder with conflicting labels fails at binding. A custom encoder owns the semantic correctness of its prompt and must treat the supplied candidate and context as read-only.

`model_identity` is optional on the Python service to preserve existing request-label behavior. Supplying an identity validates names before scoring. Its aliases are explicit, not inferred from paths. HTTP always uses the served model identity. Model selection and weight loading remain runtime-construction concerns.

Binding captures the configured encoder and distribution policy references. The built-in encoder is immutable. User-provided extensions must keep their behavior stable during execution; the library does not attempt to clone arbitrary callables.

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

## Local tensor execution policy

Transformers uses right padding because scoring selects the last real token rather than autoregressively extending a padded batch. This keeps learned absolute positions independent of batch composition. Real randomly initialized GPT-2 and Qwen2 regressions verify batch invariance without downloads.

When a model explicitly declares the native `logits_to_keep` forward parameter, the runtime projects only the suffix beginning at the earliest final real token in the batch. A single unpadded record therefore projects one position. Variable-length batches retain every required endpoint and adjust output indices accordingly. Models without that capability still require their full native logits output. Both paths preserve binary label normalization and disable KV caching. This is provider capability handling, not a second inference algorithm.

## Python 3.8 compatibility

The package and shipped Python examples use Python 3.8 syntax and standard-library APIs. Public annotations use `typing` generics, `Optional`, and `Union`; tests evaluate annotations at runtime because HTTP frameworks and dependency injection tools need more than successful imports. The core package still has no required third-party dependencies.

Domain values retain frozen dataclass equality, defensive serialization, and keyword-only construction through explicit constructors with `init=False`. This avoids the newer `slots` and `kw_only` decorator parameters without introducing a compatibility decorator or changing the public call shape. Services are behavior-owning classes with explicit, typed constructors; configuration validation and rule binding remain shared by synchronous and asynchronous entry points.

Synchronous and asynchronous runtimes share one resource-transition implementation. Synchronization stays at the execution boundary: a reentrant thread lock for synchronous use, and an async lock for one owning event loop. Async objects can be constructed outside a running loop; their first operation creates the lock and binds ownership. Use from another loop raises a deterministic error. Cancelling a queued operation does not release an active resource; a cancelled or failed shutdown enters `CLOSE_FAILED` and can be retried on the owning loop.

Python 3.8 installs PyTorch `>=2.0,<2.5` and Transformers `>=4.46.3,<4.47`. Python 3.9+ uses the newer Transformers range. Model support and native projection capabilities follow the installed provider version: Qwen2.5 works on the Python 3.8 dependency set; Qwen3 requires newer Transformers and Python. A provider without `logits_to_keep` computes full logits, so speed measurements from a newer provider do not describe that older execution path.

CI runs contracts on Python 3.8, 3.10, and 3.12, plus real CPU tensor regressions on 3.8 and 3.12. The repository's default interpreter is 3.8; use `uv sync --python 3.12 ...` to select a newer development environment.

## Component-level contracts

JSON validation, cloning, and freezing use one traversal with active-path cycle detection. Shared subtrees are accepted; cycles fail with content-free errors. Application preparation validates and freezes the document in one pass. Independent candidate support is distinguished from unit categorical mass, and ordinal expectation is shared by projection and answer validation.

Every Python file explains its boundary, and each named function has a preceding contract comment. Tests enforce those documentation requirements alongside dependency direction. The [component-contract record](decisions/component-contracts.md) describes the implementation changes, behavior-oriented test organization, and archive-comparison limits.

## Remote clients and MCP composition

`transport/client.py` owns service URL validation, wire parsing, HTTP calls, and
content-free error mapping. `ServiceEndpoint.connect()` scopes an HTTP session;
`DecisionClient` borrows it. HTTPX owns the session state transitions, and its
context manager closes connections on ordinary exit, failure, or cancellation.
No second custom resource state machine or model owner is introduced.

`serving/client_cli.py` composes one CLI invocation and its JSON input/output.
`serving/mcp.py` borrows the same client for a stdio session, fixes model identity
at startup, and exposes discovery and evaluation tools. Its MCP SDK validation
boundary sanitizes argument errors before they can echo supplied content. The
optional SDK 2.x requires Python 3.10+; core APIs and the HTTP client remain 3.8-compatible.
