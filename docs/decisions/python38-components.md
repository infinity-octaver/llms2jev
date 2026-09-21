# Python 3.8 component refactor

## Use case and boundaries

Applications running Python 3.8 need to install the library, inspect its public types, reuse decision rules, and close synchronous or asynchronous model resources reliably. The refactor retains the current `runtime=`, `encoder=`, `distribution=`, binding, and question/answer contracts.

- Domain values use explicit keyword-only constructors and frozen dataclasses. Validation, defensive serialization, equality, and `dataclasses.replace` remain available without the Python 3.10 `slots`/`kw_only` parameters.
- Services use explicit typed constructors and share configuration and binding policy. Avoiding generic construction machinery keeps `inspect.signature(LLM2Jev)` useful on Python 3.8.
- Projection separates candidate grouping from Choice/Score/Noul interpretation and normalizes each distribution once.
- One state machine owns resource transitions. Thread and event-loop synchronization remain separate. Async ownership binds on first use, rejects a second loop, and supports retrying failed or cancelled shutdown.
- Runtime-evaluable annotations use Python 3.8 `typing` forms. Modules exposing recursive JSON aliases import their recursive name so annotation evaluation also works on newer interpreters.
- Provider dependencies have Python-version constraints. Core installation needs no third-party dependency. Mypy checks every project module against Python 3.8, while skipping optional libraries' newer implementation syntax.

No generated compatibility decorator, alternate legacy implementation, or public alias is introduced.

## Verification performed

On 2026-09-21, on an Apple M4 host:

| Check | Result |
| --- | --- |
| Python 3.8.20, PyTorch 2.4.1, Transformers 4.46.3 | 153 tests passed, including real tiny GPT-2/Qwen2 tensor tests |
| Python 3.12.7 | 153 tests passed, including the native projection capability path |
| Mypy targeting Python 3.8, from both environments | All 38 source modules passed |
| Recursive compilation | Source, tests, examples, and benchmarks passed on both interpreters |
| Wheel and source distribution | Built with Hatchling |
| Fresh Python 3.8 wheel installation | Core import and evaluation passed before optional dependencies were installed |
| Installed wheel with Transformers extra, local Qwen2.5 weights | All three answer types returned through the public example; zero generated tokens |

The real-model run used `Qwen/Qwen2.5-0.5B-Instruct`, revision `7ae557604adf67be50417f59c2c2f167def9a775`, CPU, `dtype="auto"`, and the built-in encoder. Model loading was offline. Running `examples/transformers_inference.py` from a clean wheel environment produced:

| Observation | Actual result |
| --- | --- |
| Input | `My package has not arrived. Please check delivery.` |
| Department (`Choice`) | `shipping`, probability `0.5134675764451417` |
| Urgency (`Score`) | `1.2933270161281538` on the example's 0–2 rubric |
| Delivery (`Noul`) | `0.9875683188438416` |
| Usage | 740 input tokens; 0 output tokens |

This is installation and execution evidence for one example, not an accuracy or speed benchmark. Python 3.8's older Transformers dependency does not support Qwen3 and does not expose every newer model's native `logits_to_keep` optimization. Existing timings from newer dependency versions should not be transferred to this environment.

## Reproduce

```bash
UV_PROJECT_ENVIRONMENT=.venv38 uv sync --python 3.8 --locked --extra transformers --extra server --group dev
.venv38/bin/python -m unittest discover -s tests -v
.venv38/bin/python -m compileall -q src tests examples benchmarks
.venv38/bin/mypy src/llm2jev
uv build
uv venv --python 3.8 /tmp/llm2jev-wheel-check
uv pip install --python /tmp/llm2jev-wheel-check/bin/python 'dist/llm2jev-0.1.0-py3-none-any.whl[transformers]'
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /tmp/llm2jev-wheel-check/bin/python examples/transformers_inference.py --model-path /path/to/cached/qwen2.5/snapshot
```

CI covers Python 3.8/3.10/3.12 contracts and Python 3.8/3.12 CPU tensor execution. Real-model files are not required by the test suite.
