# Implementation plan

## Delivered architecture

| Stage | Status | Result |
| --- | --- | --- |
| Shared scoring contracts | Implemented | Runtime protocols, messages, label configuration, explicit model identity, and errors in contracts.py |
| Reusable rule compilation | Implemented | QuestionPlan and CandidateSpec separate rules from state; executable rules fail before scoring |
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

## Compatibility decisions

Applications inject execution with `runtime=`, encode candidates through `ProbeEncoder.encode(probe)` and `encoder=`, and configure probability policy through `distribution=`. Custom runtimes return `BinaryScores`. Rule compilation and score projection are internal; applications bind rules through the service.

Keep the existing rounded response.json display. Use to_json for new machine output and migrate examples. Keep public container interfaces, with internal immutable snapshots providing execution isolation. Python strict model validation is explicit; HTTP always checks the served model.

The runtime refactor preserves the available execution choices, probability semantics, ownership behavior, and content privacy. Internal import paths are not a second API. Deployment instructions live in guides, design rationale in architecture/decision records, and probability assumptions in the protocol specification. README is the repository entry point rather than a duplicate specification.

## Verification

Required checks are the full unittest suite, compileall, mypy, package build, and example/documentation checks. ASGI tests use FastAPI and in-process clients. Deterministic scoring tests require no model downloads. CPU tensor tests require the optional PyTorch dependency and report explicit skips when unavailable. CI separates the minimal dependency matrix from tensor-enabled checks. A passing mocked suite is not GPU deployment evidence.

The [evaluation protocol](evaluation.md) defines the evidence needed for model quality and serving claims. The [privacy contract](privacy.md) records what is intentionally serialized and what is excluded from diagnostics.

## Remaining workload work

- Evaluate ticket routing and semantic filtering against labeled data and a generated-label baseline.
- Measure model calibration, candidate-count/context-length scaling, and useful application thresholds.
- Evaluate Ollama model/version compatibility, exact label coverage within the top 20 tokens, and sequential-request latency.
- Define token-budget admission, per-record alignment, partial failures, and usage attribution before adding cross-request batching.

Ollama requires one generated token per candidate to expose label logprobs; this is the explicit exception to the original strict prefill-only design. Transformers remains prefill-only. Generated text is never parsed into answers. There is no implicit model routing, guessed probability for missing labels, or automatic workflow action.

## 0.1.0 release validation

- Fixed batch-dependent absolute positions by setting right padding at the Transformers boundary.
- Added capability-based native tail-logit projection; tiny GPT-2/Qwen2 tests check batch invariance and equivalence with full logits.
- Built a wheel and ran it in a separate environment with real Qwen weights on Apple M4/MPS. Published per-record observations, model revisions, runtime versions, quality counts, a projection ablation, and label/JSON baselines.
- Recorded a real subprocess demonstration at wall-clock speed, including an incorrect decision. See [local results](evaluation.md#real-local-runs).
- Live Ollama execution succeeded but its sample routing decision was incorrect. Default small-model binary configurations also failed the refund smoke task; configured execution improved but is not production-ready.
- Release scope is an isolated branch based on `39243f7` plus these validated changes. Concurrent workspace API/module migrations were not included.

Remaining: held-out application evaluation, calibration and abstention, constrained-JSON comparison, many-candidate/long-context scaling, downstream filter economics, and deployment-specific provider validation. The measured speedups do not establish universal end-to-end application savings.

Version 0.1.1 corrects public documentation/media links using a dedicated public release snapshot repository. Its runtime code is identical to the benchmarked 0.1.0 wheel; existing private repository history is not published.
