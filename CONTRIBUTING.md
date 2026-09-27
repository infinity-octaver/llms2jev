# Contributing to LLM2Jev

PRs are welcome. Help make bounded decisions reliable and measurable: fix a failing
case, improve documentation, add a reproducible workload, or improve a runtime.
Submit issues and PRs to https://github.com/Qingbolan/llms2jev-releases.

## Propose a focused change

Explain the concrete use case, current behavior, and intended result. Small fixes
can go directly to a PR. Discuss public API changes, new dependencies, providers,
and architecture changes in an issue first. Avoid unrelated cleanup in a bug fix.

Credit sources of adapted ideas and code, and retain required license notices.
The public decision vocabulary and state/questions design are inspired by
[TypeSafe’s Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev)
and its [API primitives](https://docs.typesafe.ai/introduction).
Do not present local speed measurements as Jev results or calibrated accuracy.

## Development and verification

Use Python 3.8-compatible syntax and type annotations. CI checks Python 3.8, 3.10,
and 3.12; provider tensor checks run on 3.8 and 3.12. From a source checkout:

```bash
uv sync --python 3.8 --group dev
uv run python -m unittest discover -s tests -v
uv run python -m compileall -q src tests examples benchmarks tools
uv run mypy src/llms2jev
uv run python examples/bound_evaluation.py
uv build
```

For model adapter or tensor changes, install `uv sync --extra transformers --group dev`
and run the suite again. Repeat compatibility checks with Python 3.12. Deterministic
tests must run without network access or model downloads. Model-backed measurements
are separate evidence; report skipped checks and environment limitations explicitly.

## Implementation rules

- Keep public imports deliberate and preserve documented public and wire behavior;
  discuss intentional breaking changes and document migration before merging.
- Keep domain validation in `core`, scoring contracts in `contracts.py`, orchestration
  in `application`, algorithms in `inference`, and model/resource ownership in `runtime`.
  Providers must not import each other or inference implementations.
- Consolidate shared invariants instead of adding duplicate checks or legacy fallbacks.
  Use explicit lifecycle states for resources and keep diagnostic errors free of input content.
- Explain each Python module’s architecture in its docstring and each named function’s
  contract in a preceding comment. Describe ownership, invariants, and failure behavior.
- Add regression tests for behavior changes and valid/invalid cases for validation rules.
  Update affected examples and documentation together with the implementation.

See [architecture](docs/architecture.md), [privacy](docs/privacy.md), and
[evaluation requirements](docs/evaluation.md) for the full contracts.

## PR checklist

- Describe the problem and resulting behavior; link the relevant issue if there is one.
- List verification commands and results, including skips or checks not run.
- Identify API, probability, dependency, and lifecycle assumptions that changed.
- Include example JSON when changing a wire contract and migration instructions for breaking changes.
- For performance claims, provide hardware, model revision, dependency versions, raw
  observations, timing boundaries, a minimal baseline, and correctness results.
- Exclude credentials, private inputs, downloaded model weights, and generated build artifacts.

Keep commits focused with concise imperative subjects. Maintainer review checks
behavior, architecture, attribution, and evidence before a change is merged.
