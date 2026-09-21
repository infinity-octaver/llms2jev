# Local inference experiment

This benchmark uses an installed wheel, real weights, and explicit device synchronization. Downloads and model loading are excluded from warmed timings. The first call to each method and shared model load are reported separately. Twelve hand-authored English refund examples are a smoke dataset, not a held-out evaluation or production accuracy claim. The threshold is fixed at 0.5 before execution.

Methods use the same Qwen3-0.6B model, float32 weights, MPS device, non-thinking chat template, and records:

- `binary`: public `LLM2Jev.bind(...).evaluate(...)`, one candidate, typed output and conditional yes/no probability, no decoding.
- `label`: greedy generation of one token, shorter task prompt, KV cache enabled; unexpected labels count as invalid.
- `json`: greedy generation of a boolean JSON object, at most 32 new tokens, KV cache enabled; malformed outputs count as invalid. This is prompted JSON, **not grammar-constrained decoding**.

Three repetitions rotate method order. Timings include preparation, tokenization, model work, host transfer, and output parsing/assembly. They exclude network calls. Methods share loaded weights but no KV/prefix cache between calls. Different prompts are intentional end-to-end alternatives, so the comparison does not isolate decoding cost. All individual observations and outputs are retained. Repeated records do not increase the unique labeled sample count.

## Reproduce

This Qwen3 benchmark requires the newer provider dependencies; explicitly select Python 3.12. The Python 3.8 installation smoke run uses Qwen2.5 instead; see [the compatibility record](../docs/decisions/python38-components.md).

```bash
uv build
uv venv --python 3.12 /tmp/llm2jev-bench
uv pip install --python /tmp/llm2jev-bench/bin/python 'dist/llm2jev-0.1.0-py3-none-any.whl[transformers]'
/tmp/llm2jev-bench/bin/python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]))'
# Use the returned snapshot path:
/tmp/llm2jev-bench/bin/python benchmarks/local_inference.py --model /path/to/snapshot --output benchmarks/results/local.json
```

CPU and CUDA can be selected with `--device`. Absolute times vary with hardware, installed dependency versions, thermal state, and other work. `results` records the exact versions used. Model loading is local-only in production; downloading is a separate explicit step.

## Actual-run video

`record_terminal.py` captures a running subprocess's output into video frames on the wall clock. It does not invent terminal events or inference delays. Its JSON sidecar preserves timestamps and raw output. The final three seconds hold the completed screen for readability. Pillow and system FFmpeg are media tooling only, not library dependencies.

```bash
uv pip install --python /tmp/llm2jev-bench/bin/python pillow
/tmp/llm2jev-bench/bin/python benchmarks/record_terminal.py --output docs/assets/local-inference.mp4 /tmp/llm2jev-bench/bin/python -u benchmarks/live_demo.py --model /path/to/snapshot
```

The small demo is separate from the repeated benchmark. Its displayed per-call times are its own measurements. No production customer data or private prompts are used.
