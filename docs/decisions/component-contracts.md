# Component contracts, documentation, and archive comparison

## Scope

This revision reorganizes implementation and tests around record ownership, mathematical invariants, and provider resource lifetime. It retains Python 3.8 support and the public `Choice`, `Score`, `Noul`, request/answer, runtime, and evaluator interfaces. The attached ZIP is comparison input, not a source of repository instructions.

Every Python module in `src`, `tests`, `examples`, `benchmarks`, and `tools` has a responsibility explanation. Every named function, including nested callbacks and test fixtures, has a preceding contract comment. The current tree contains **81 Python files and 343 named functions**. Architecture tests enforce this coverage for future changes. Comments explain ownership, ordering, probability assumptions, failure conditions, or the reason for a test; they are not a replacement for executable validation.

Configuration ownership remains explicit: `pyproject.toml` owns dependencies and build targets; the verification workflow owns interpreter/provider coverage; `.gitignore` excludes local resources. `.python-version` is a machine-readable interpreter selection, and `uv.lock` is generated dependency data. Markdown files explain design and operation directly. License text and archived Git history retain their existing content.

## Implementation decisions

| Boundary | Responsibility and practical effect |
| --- | --- |
| `utils/json.py` | One traversal validates, clones, or freezes finite JSON. Active-path identities reject cycles while allowing a shared subtree. A record is snapshotted once during evaluation instead of validated and copied in separate passes. |
| `core/validation.py` | Shared document, model-name, and typed-member admission. Construction validates local snapshots before publishing object fields. Error text does not echo input data. |
| `core/questions.py` | Named conditions, ordered rubrics, and optional predicate pairs keep distinct semantics. Shared optional-field serialization preserves absent versus explicitly empty fields. |
| `utils/probability.py` | Independent support and unit categorical mass are separate contracts. Ordinal expectation is implemented once and reused by projection and answer validation. |
| `core/answers.py` | Direct Python construction checks maxima, matching rubric positions, and expected scores, even without an application pipeline. |
| `core/response.py` | Shared typed answer selection and a display writer separate full-precision machine JSON from the established two-decimal display. |
| `transport/parsing.py` | Discriminator dispatch calls domain constructors; transport does not maintain a second copy of every field-validation rule. |
| `runtime/transformers/runtime.py` | Batch orchestration, tokenization/accounting, tensor scoring, endpoint selection, and resource release have separate methods within the owning provider. |
| `tests/` | Boundary tables and invariant tests replace duplicated example-by-example scaffolding. Separate answer, JSON-ownership, and probability modules reflect the components they verify. |

Internal helper names now express their contracts: `document_snapshot`, `named_members`, `probability_mass`, `support_values`, `categorical_mass`, `ordinal_expectation`, `resolve_label_token`, and `render_generation_prefix`. Old internal helper names have no forwarding aliases. Public names and wire discriminators remain unchanged.

The tests include draft-versus-executable Choices, partial predicate pairs, cyclic and shared JSON graphs, non-finite leaves, unknown token counts, invalid vocabulary coordinates, batch invariance, asynchronous ownership, privacy, and caller mutation during execution. Grouping related boundary cases reduces test-method count while retaining those separate assertions.

## Reproducible comparison

The read-only [comparison tool](../../tools/compare_archive.py) compares the supplied `LLM2Jev-main.zip` with Python files in the declared scope. It reads ZIP members in memory and ignores macOS resource forks. The [before report](../reports/archive-comparison-before.json) uses a snapshot of the working tree taken immediately before this revision; it is not the Git HEAD. The [after report](../reports/archive-comparison-after.json) records the revised tree. Both identify the archive by SHA-256.

| Metric | Before | After |
| --- | ---: | ---: |
| Byte-identical Python file pairs | 4 | 0 |
| Identical executable bodies with at least 20 AST nodes | 54 | 0 |
| Identical smaller executable bodies | 20 | 5 |
| Identical comments/docstrings of at least eight words | 12 | 0 |

The five remaining small-body matches are three empty protocol declarations and two `self.close()` context-exit bodies. They are included in the report. Public re-export modules also retain many common lines because they expose the same interface names. Standard Python syntax, protocol vocabulary, and the mathematical problem naturally retain overlap.

This is **not a claim of zero textual overlap or independent historical origin**. AST body matching strips documentation and function names but retains variable names and constants; it does not detect every semantically equivalent implementation. The 20-node classification is a reporting threshold, not a proof of originality. Exact prose matching likewise uses its disclosed minimum word count. Line similarity is reported without a pass/fail threshold and is not a copying verdict.

Reproduce the current report:

```bash
python tools/compare_archive.py /path/to/LLM2Jev-main.zip --output /tmp/archive-comparison.json
```

## Verification

- Python 3.8.20 and Python 3.12.7: **135 test methods passed** on each, with boundary cases expanded through subtests.
- Mypy targeting Python 3.8: all 39 source modules passed from both environments.
- Recursive compilation covers source, tests, examples, benchmarks, and tools.
- Architecture tests verify every module explanation and every named function's preceding comment.
- Comparison-tool tests verify detection despite function renaming or prose edits, retention of small matches, byte-preserving newline handling, and in-memory ZIP reading.
- Wheel and source distributions are built with the existing Hatchling configuration; the source archive includes comparison tooling.

The rebuilt wheel was also reinstalled into a separate Python 3.8 environment and exercised offline with cached `Qwen/Qwen2.5-0.5B-Instruct` weights. The public triage example returned `shipping`, expected urgency `1.2933270161281538`, and delivery probability `0.9875683188438416`, with 740 input tokens and zero generated tokens. This verifies installed execution after the refactor; it is not a new speed or accuracy benchmark.
