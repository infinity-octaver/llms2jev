# Evidence API and package ownership

Status: implemented.

## Application boundary

An application defining reusable routing rules needs one binding operation and a runtime. Exposing a second compilation function and a response-assembly function forced low-level callers to retain parallel request/task state and keep it aligned themselves. The bound evaluation path already owns this information.

`RuleCompiler.compile()` now has one executable validation contract and returns a `DecisionPlan` containing `CriterionSpec` values grouped by decision. `DecisionProjector.project()` interprets a `BinaryScores` batch against that captured plan and owns the configured distribution policy. Both are internal collaborators. Standalone compiler/assembler wrappers and the non-executable compilation mode have been removed.

## Customization surface

| Responsibility | Interface |
| --- | --- |
| Inspect a candidate with its input context | `CandidateProbe` |
| Produce runtime messages | `ProbeEncoder.encode(probe)` |
| Use the bundled structured rendering policy | `StructuredProbeEncoder` |
| Convert candidate evidence into a distribution | `DistributionPolicy` callable |
| Use the defined relative-support calculation | `RelativeSupport()` |

Configure services with `LLM2Jev(runtime=..., encoder=..., distribution=...)`, or the asynchronous equivalent. Custom encoders implement `encode(probe)`. Ordinary `bind()`, `evaluate()`, runtime scoring, and question/answer wire fields retain their semantics. Encoding output and mathematical formulas are unchanged by this refactor.

## Build boundary

Hatchling builds the wheel from `src/llm2jev` only. The source target additionally carries tests, guides, examples, and benchmark evidence. This replaces both setuptools discovery and the separate manifest with explicit target ownership in one configuration file. Agent instructions, bytecode caches, and prompt authoring files are excluded. The optional server environment reuses the Ollama extra rather than declaring its HTTP dependency twice.

The `test` and `typing` dependency groups can be installed independently; `dev` composes them for the established development commands. Project metadata describes typed decision operators and runtime injection. Standard packaging keys and justified dependency requirements are retained.
