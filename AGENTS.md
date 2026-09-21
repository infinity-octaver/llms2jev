# Repository Guidelines

## Project Structure & Module Organization

This repository uses a Python `src` layout. Keep stable public imports in `src/llm2jev/__init__.py`. Protocol and domain objects live in `src/llm2jev/core/`; binary compilation, prompt rendering, normalization, and response assembly live in `src/llm2jev/inference/`. Shared scoring protocols live in `src/llm2jev/contracts.py`; model adapters live in `src/llm2jev/runtime/`, and HTTP parsing and routing live in `src/llm2jev/transport/`. Runtime code must not import inference implementations. Shared internal JSON and probability helpers belong in `src/llm2jev/utils/`, not the public package API. Tests mirror these responsibilities under `tests/` using `test_<module>.py` names.

`inference/compilation/` owns state-independent rule snapshots. `application/` owns binding and evaluation lifetime and depends on scoring contracts, never concrete runtimes. Model execution and resource ownership belong to `runtime/`, with independent `ollama/` and `transformers/` provider packages and shared lifecycle state machines. `transport/` owns framework-free parsing and routes; `serving/` composes the application and owns HTTP lifespan and CLI startup. Providers must not import each other. Dependency tests must recurse into subpackages. Keep diagnostic representations and HTTP errors free of rule/state/prompt content. See `docs/architecture.md` and `docs/privacy.md`.

Use `BinaryRuntime`, `AsyncBinaryRuntime`, and `BinaryScores` as the scoring contract names, and inject runtimes with `LLM2Jev(runtime=...)`. The runtime naming migration intentionally replaces the former Python names without aliases; question/answer wire semantics remain compatible. The `llm2jev-serve` command points to `llm2jev.serving.cli:main`.

Rendering extensions implement `ProbeEncoder.encode(CandidateProbe)` and are injected with `encoder=`; probability policies are callables injected with `distribution=`. `RuleCompiler` and `DecisionProjector` are internal collaborators, not root exports. Keep build contents in pyproject.toml's Hatchling targets; do not reintroduce a separate package manifest. Exclude prompt authoring files and agent instructions from distributions.

Design documents live in `docs/`. Read `docs/concepts.md` for the target wire behavior, `docs/binary-question-design.md` for the binary-reranker approach, and `docs/implementation-plan.md` for status and sequencing. Update the plan when completing a stage or changing an architectural decision.

## Build, Test, and Development Commands

- `uv sync --group dev` installs the package and ASGI test dependencies.
- `uv sync --extra transformers --group dev` also installs the optional inference dependencies for CPU tensor tests; tests do not load model files.
- `uv run python -m unittest discover -s tests -v` runs the complete test suite.
- `uv run python -m compileall -q src tests` recursively checks syntax for source and tests.
- `uv run mypy src/llm2jev` checks public and internal type annotations.
- `uv build` verifies source and wheel package construction.

Python 3.8 or newer is required. Run compatibility checks on Python 3.8 and a current development interpreter; postponed annotations alone do not prove runtime compatibility.

## Coding Style & Naming Conventions

Use four-space indentation, Python 3.8-compatible type annotations, and standard-library features unless a dependency has a demonstrated need. Use `PascalCase` for public classes, `snake_case` for functions and modules, and leading underscores for internal helpers. Keep public APIs small and re-export them deliberately from `llm2jev.__init__`. Immutable protocol objects use frozen dataclasses with explicit keyword-only constructors (`init=False`); do not use the newer `slots=` or `kw_only=` decorator parameters. Use `typing` generics and `Optional`/`Union` so runtime annotation evaluation works on 3.8. No formatter or linter is currently configured; follow the existing style and avoid unrelated formatting changes.

## Testing Guidelines

Every Python module, including packages, tests, examples, benchmarks, and tools, must explain its architectural responsibility in a module docstring. Place a contract comment immediately before each named function (before its decorators), explaining its invariant, ownership, algorithm, or failure behavior. Avoid comments that merely restate the function name. Documentation coverage is checked in `tests/architecture/test_documentation.py`.

Use `unittest.TestCase` and descriptive `test_<behavior>` methods. Every validation rule needs both a valid serialization case and an invalid-input case. Model-facing work should first use deterministic fake runtimes; tests must not require network access or model downloads. Run the full suite and recursive compile check before submitting changes.

## Commit & Pull Request Guidelines

Use concise imperative subjects, for example `Add binary question compiler`. Keep commits focused. Use `Silan.Hu <silan.hu@u.nus.edu>` as the author and committer. Pull requests should explain the behavior change, list verification commands, link relevant issues, and identify any protocol or probability assumptions. Include sample JSON for wire-format changes; screenshots are unnecessary unless a UI is added.

## Architecture Notes

The inference path is binary: compile each question candidate, read next-token `yes`/`no` scores, and assemble Jev-compatible probabilities. Transformers is prefill-only. Ollama uses a one-token request solely to obtain label logprobs from its public API; report actual usage and reject missing labels instead of guessing probabilities. Do not parse generated text into answers or freeze prompt field names without supporting evaluation evidence.
