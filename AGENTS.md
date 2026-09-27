# Working on the decision runtime

Start with the application behavior being changed: a record enters an evaluator,
a fixed set of questions is scored, and application code consumes typed results.
Keep the change tied to that use case. Contributor setup and PR expectations are
in [CONTRIBUTING.md](CONTRIBUTING.md); this file records implementation constraints.

## Ownership along an evaluation

| Boundary | Responsibility and extension point |
| --- | --- |
| `core/` | Validate question, request, and answer values; define their wire representation. |
| `inference/compilation/` | Snapshot reusable rules independently of record state. |
| `application/` | Bind rules, isolate each evaluation's state, and coordinate scoring through contracts. |
| `inference/` | Encode `CandidateProbe` values, apply distribution policies, and project scores into answers. |
| `contracts.py` | Define `BinaryRuntime`, `AsyncBinaryRuntime`, and `BinaryScores`. |
| `runtime/` | Own model execution and resource lifetimes; keep Ollama and Transformers providers independent. |
| `transport/` | Parse requests and route responses without owning the web framework lifecycle. |
| `serving/` | Compose the HTTP application and CLI; own startup and shutdown. |
| `utils/` | Hold internal JSON traversal and probability invariants used across boundaries. |

Application orchestration must not depend on a concrete provider. Providers must
not depend on inference implementations or each other. Architecture checks must
inspect nested packages, not only top-level modules. Lifecycle changes belong in
the shared state machines, with tests for close, failure, and cancellation paths.

Inject execution through `LLM2Jev(runtime=...)`, prompt encoding through
`encoder=` and `ProbeEncoder.encode(CandidateProbe)`, and probability policy
through `distribution=`. Keep `RuleCompiler` and `DecisionProjector` internal.
The explicit exports in `src/llms2jev/__init__.py` define the public Python surface;
internal helpers are not additional extension APIs. The console entry remains
`llms2jev.serving.cli:main`.

## Invariants that changes must preserve

- Transformers reads next-token logits without generating an answer. Ollama requests
  one token to obtain exact yes/no logprobs, reports actual usage, and fails if either
  label is unavailable. Generated prose is not an alternative answer parser.
- Preserve documented public behavior and JSON contracts. The completed runtime and
  encoder migrations intentionally removed old Python names; do not restore aliases
  or obsolete execution paths without an explicit specification change.
- Record state, rules, and rendered prompts must not leak through diagnostic reprs
  or HTTP errors. Follow [privacy.md](docs/privacy.md) when adding exceptions.
- Put each invariant under one responsible component. Resolve duplicated logic at
  that boundary rather than introducing parallel validation or fallback paths.
- Prompt schema changes need evaluation evidence. Probability concentration must
  not be described as calibrated correctness; report the assumptions behind scores.

## Python and distribution constraints

The minimum interpreter is Python 3.8. Use `typing` generics and `Optional`/`Union`;
verify evaluated annotations as well as parsing. Immutable dataclasses use
`init=False` and explicit keyword-only constructors instead of newer decorator
options such as `slots=` or `kw_only=`. Follow the surrounding four-space Python
style and existing class/function naming conventions. Justify new dependencies
with the workload they enable.

Every Python module in source, tests, examples, benchmarks, and tools needs a
responsibility docstring. Immediately before each named function, including its
decorators, explain a useful contract: ownership, an invariant, an algorithm, or
failure behavior. The documentation checks enforce this coverage.

Hatchling targets in `pyproject.toml` own package contents. Keep agent instructions,
prompt-authoring files, credentials, and model weights out of distributions; do
not add a second manifest for the same ownership decision.

## Verification and delivery

Use deterministic runtime doubles for contract tests. Extend the appropriate
`unittest` cases under `tests/`, covering accepted serialization and rejected input
when validation changes. Ordinary tests must not fetch models or require a network.
Run tensor checks with the optional provider dependencies installed, and verify
compatibility on Python 3.8 and a current development interpreter.

Before submitting, run the full suite and recursive syntax check:

```bash
uv sync --group dev
uv run python -m unittest discover -s tests -v
uv run python -m compileall -q src tests examples benchmarks tools
uv run mypy src/llms2jev
uv build
```

For tensor work, install `uv sync --extra transformers --group dev` first.
Use [concepts.md](docs/concepts.md) for wire semantics,
[binary-question-design.md](docs/binary-question-design.md) for scoring design,
and [architecture.md](docs/architecture.md) for dependency boundaries. Update
[implementation-plan.md](docs/implementation-plan.md) when a stage or architectural
decision changes. PRs need the behavioral result, verification evidence, relevant
issues, and changed assumptions; wire changes also need example JSON.

Commits made by the coding agent must use `Silan.Hu <silan.hu@u.nus.edu>` for both
author and committer, with focused changes and concise action-oriented subjects.
Preserve source attribution and licenses. Wording changes, similarity scores,
and edited Git dates are not proof of independent origin. Record documentation
maintenance as ordinary commits without rewriting earlier history.
