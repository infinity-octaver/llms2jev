# Implementation plan

## Delivered architecture

| Stage | Status | Result |
| --- | --- | --- |
| Shared scoring contracts | Implemented | Runtime protocols, messages, label configuration, explicit model identity, and errors in contracts.py |
| Reusable rule compilation | Implemented | DecisionPlan and CriterionSpec separate rules from state; executable rules fail before scoring |
| Execution snapshots | Implemented | One immutable state snapshot per execution; assembly uses only the captured plan |
| Bound Python API | Implemented | bind, BoundEvaluator, lazy ordered iter_evaluate |
| Native asynchronous API | Implemented | AsyncLLM2Jev, AsyncBoundEvaluator, synchronous/asynchronous input streams |
| Ollama scoring | Implemented | Sync/async HTTP clients share one-token logprob policy; missing labels fail explicitly |
| Ollama service | Implemented | Independent FastAPI/Uvicorn app, lifespan ownership, bearer key and served-model listing |
| Shared HTTP application path | Implemented | FastAPI route calls the same async service and distinguishes 422/404 from runtime failures |
| Resource ownership | Implemented | Owned sync/async clients serialize scoring/close; evaluators borrow runtimes and never stop the Ollama daemon |
| Input and output correctness | Implemented | Score shape and finite JSON validation, defensive exports, full-precision to_json |
| Label and identity configuration | Implemented | Default renderer adopts runtime labels; optional strict identity preserves existing Python request-label behavior |
| English documentation and examples | Implemented | README, API reference, architecture, protocol behavior, model-free and local-model examples |
| Compilation/execution separation | Implemented | Candidate plans have no execution dependency; prepared state belongs to execution |
| Shared service policy | Implemented | One typed configuration and binding implementation for synchronous and asynchronous services |
| Adapter decomposition | Implemented | Ollama wire semantics, validated configuration, and client execution have separate ownership |
| Transport decomposition | Implemented | Framework-free parsing, route policy, app composition, and CLI startup are separate modules |
| Content privacy | Implemented | Content-free diagnostic representations, route-local sanitized errors, no upstream body interpolation |
| Repository verification | Implemented | Tests mirror module responsibilities; recursive dependency guards, documentation links, CI across Python versions |
| Runtime architecture | Implemented | BinaryRuntime/AsyncBinaryRuntime ports, BinaryScores values, independent Ollama/Transformers provider packages |
| Application ownership | Implemented | Services, bound evaluators, and per-call preparation moved out of inference into application/ |
| Serving composition | Implemented | HTTP resource ownership and CLI moved into serving/; transport has no runtime imports |
| Evidence-oriented API | Implemented | CandidateProbe, ProbeEncoder, and DistributionPolicy are the customization surface; RuleCompiler and DecisionProjector own internal execution algorithms |
| Python 3.8 component portability | Implemented | Explicit keyword-only value constructors, runtime-evaluable annotations, typed service entry points, versioned provider dependencies, and a 3.8/3.12 tensor CI matrix |
| Component contracts and documentation | Implemented | Shared checked JSON traversal and domain boundaries; separated probability contracts and tensor phases; behavior-oriented tests; module/function documentation guards and reproducible archive comparison |
| Shared lifecycle transitions | Implemented | One resource state machine; async synchronization binds lazily to the first event loop, rejects loop migration, and preserves cancellation/close retry semantics |
| Single build specification | Implemented | Hatchling wheel/source targets replace setuptools discovery and MANIFEST.in; test/type groups are independently installable |
| Padding and projection correctness | Implemented | Explicit right padding, capability-based native tail projection, real tiny-model batch/projection equivalence regression |
| Installed local inference evidence | Measured | Real local model runs, generated-label and JSON baselines, projection ablation, raw observations and recorded subprocess video |
| Workload positioning and project review | Documented | Refund-filter walkthrough, prior-work comparison, failure workloads, and an evidence-based review; performance validation remains pending |

## Compatibility decisions

Applications inject execution with `runtime=`, encode candidates through `ProbeEncoder.encode(probe)` and `encoder=`, and configure probability policy through `distribution=`. Custom runtimes return `BinaryScores`. Rule compilation and score projection are internal; applications bind rules through the service.

Keep the existing rounded response.json display. Use to_json for new machine output and migrate examples. Keep public container interfaces, with internal immutable snapshots providing execution isolation. Python strict model validation is explicit; HTTP always checks the served model.

The runtime refactor preserves the available execution choices, probability semantics, ownership behavior, and content privacy. Internal import paths are not a second API. Deployment instructions live in guides, design rationale in architecture/decision records, and probability assumptions in the protocol specification. README is the repository entry point rather than a duplicate specification.

## Verification

Current component and documentation results are recorded in [component contracts](decisions/component-contracts.md), including the exact scope and limits of archive comparison.

The [Python 3.8 refactor record](decisions/python38-components.md) contains the completed dual-interpreter checks and installed-wheel Qwen2.5 output.

Python 3.8 compatibility is verified with an actual 3.8 interpreter, including runtime type introspection and keyword-only construction. Use `UV_PROJECT_ENVIRONMENT=.venv38 uv sync --python 3.8 --extra transformers --extra server --group dev`, then `.venv38/bin/python -m unittest discover -s tests -v` and `.venv38/bin/mypy src/llm2jev`. Repeat the suite on Python 3.12. Build and install the wheel into a separate 3.8 environment before exercising a cached local model. See [compatibility decisions](architecture.md#python-38-compatibility).

Required checks are the full unittest suite, compileall, mypy, package build, and example/documentation checks. ASGI tests use FastAPI and in-process clients. Deterministic scoring tests require no model downloads. CPU tensor tests require the optional PyTorch dependency and report explicit skips when unavailable. CI separates the minimal dependency matrix from tensor-enabled checks. A passing mocked suite is not GPU deployment evidence.

The [evaluation protocol](evaluation.md) defines the evidence needed for model quality and serving claims. The [privacy contract](privacy.md) records what is intentionally serialized and what is excluded from diagnostics.

## Remaining workload work

- Completed: fixed Transformers padding invariance and verified native tail projection against full logits with actual tiny GPT-2/Qwen2 models. See [local evaluation](evaluation.md#real-local-runs) for installed-wheel evidence.
- Evaluate refund detection at a predefined recall target, including filter cost and avoided downstream calls; compare keyword/classifier and minimal generated-answer baselines.
- Evaluate a four-queue, 500-record routing job at a predefined automatic-routing error budget; account for its 2,000 candidate evaluations.
- Measure model calibration, candidate-count/context-length scaling, and useful application thresholds.
- Evaluate Ollama model/version compatibility, exact label coverage within the top 20 tokens, and sequential-request latency.
- Publish beneficial and losing regions, including high filter pass rates, long contexts, many candidates, and a one-token generated-label baseline. Include memory exhaustion and capability failures in results.
- Define token-budget admission, per-record alignment, partial failures, and usage attribution before adding cross-request batching.

Ollama requires one generated token per candidate to expose label logprobs; this is the explicit exception to the original strict prefill-only design. Transformers remains prefill-only. Generated text is never parsed into answers. There is no implicit model routing, guessed probability for missing labels, or automatic workflow action.

## Attribution and contributor onboarding

Completed: README and API documentation explicitly credit TypeSafe’s Jev for the
state/questions interface and Choice, Score, and Noul vocabulary. The contribution
guide and PR template document architecture, regression testing, compatibility,
and reproducible performance evidence requirements.

## CLI and MCP delivery

Version 0.3.0 packages the client commands and stdio MCP composition over
a shared HTTP boundary, with a English quickstart and executable stdio client
example. MCP SDK 2.x is optional and isolated from core imports; CI checks its
protocol on Python 3.10 and 3.12. Release packaging includes the HTTP client and optional MCP entry points.
See [CLI/MCP validation](reports/cli-mcp-validation.md) for actual run evidence.

## Distribution naming

Version 0.3.3 publishes as `llms2jev`. Public Python imports and console commands
remain unchanged. Installation errors, benchmark metadata lookups, self-referenced
extras, and installation instructions use the new distribution name. Existing
users must uninstall the old distribution before installing the renamed package.

Version 0.3.4 republishes the original implementation after PyPI rejected the
deleted 0.3.3 filenames. Only release metadata and installation references change.

Version 0.4.0 migrates the Python namespace, console commands, and environment
variable prefix to `llms2jev` / `LLMS2JEV_`. No old namespace or command aliases
are shipped. Decision classes, wire contracts, and runtime behavior are unchanged.
