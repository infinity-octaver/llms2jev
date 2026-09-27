# Local inference experiment

This benchmark uses an installed wheel, real weights, and explicit device synchronization. Downloads and model loading are excluded from warmed timings. The first call to each method and shared model load are reported separately. Twelve hand-authored English refund examples are a smoke dataset, not a held-out evaluation or production accuracy claim. The threshold is fixed at 0.5 before execution.

Methods use the same Qwen2.5-0.5B-Instruct model, float32 weights, MPS device, non-thinking chat template, and records:

- `binary`: public `LLM2Jev.bind(...).evaluate(...)`, one candidate, typed output and conditional yes/no probability, no decoding.
- `label`: greedy generation of one token, shorter task prompt, KV cache enabled; unexpected labels count as invalid.
- `json`: greedy generation of a boolean JSON object, at most 32 new tokens, KV cache enabled; malformed outputs count as invalid. This is prompted JSON, **not grammar-constrained decoding**.

The canonical run uses `--configured-refund`: the explicit refund example encoder and `Yes`/`No` labels selected using four separate configuration examples. The one-token baseline uses the identical prompt; JSON changes only the requested output format and accepts a single Markdown JSON fence before parsing. Generated labels are case-insensitive in the final script. The native projection ablation (`binary_full_logits`) changes only projection selection.

Three repetitions rotate method order. Timings include preparation, tokenization, model work, host transfer, and output parsing/assembly. They exclude network calls. Methods share loaded weights but no KV/prefix cache between calls. Different prompts are intentional end-to-end alternatives, so the comparison does not isolate decoding cost. All individual observations and outputs are retained. Repeated records do not increase the unique labeled sample count.

## Reproduce

```bash
uv build
uv venv --python 3.12 /tmp/llms2jev-bench
uv pip install --python /tmp/llms2jev-bench/bin/python 'dist/llms2jev-0.4.0-py3-none-any.whl[transformers]'
/tmp/llms2jev-bench/bin/python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision="7ae557604adf67be50417f59c2c2f167def9a775", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]))'
# Use the returned snapshot path:
/tmp/llms2jev-bench/bin/python benchmarks/local_inference.py --model /path/to/snapshot --configured-refund --output benchmarks/results/local.json
```

CPU and CUDA can be selected with `--device`. Absolute times vary with hardware, installed dependency versions, thermal state, and other work. `results` records the exact versions used. Model loading is local-only in production; downloading is a separate explicit step.

## Actual-run video

`record_terminal.py` captures a running subprocess's output into video frames on the wall clock. It does not invent terminal events or inference delays. Its JSON sidecar preserves timestamps and raw output. The final three seconds hold the completed screen for readability. Pillow and system FFmpeg are media tooling only, not library dependencies.

```bash
uv pip install --python /tmp/llms2jev-bench/bin/python pillow
/tmp/llms2jev-bench/bin/python benchmarks/record_terminal.py --output docs/assets/local-inference.mp4 /tmp/llms2jev-bench/bin/python -u benchmarks/live_demo.py --model /path/to/snapshot
```

The small demo is separate from the repeated benchmark. Its displayed per-call times are its own measurements. No production customer data or private prompts are used.

## Retained unsuccessful runs

Reports without `configured` use the default encoder and lowercase labels. Qwen3 and Qwen2.5 scored every record positive. The original Qwen2.5 generated-label parser required exact lowercase, so its capitalized `Yes` outputs were counted invalid; accepting case changes gives 6/12 correct. This parsing issue is fixed in the final script. The `configured-strict-json` run rejected fenced JSON. The canonical configured run accepts that wrapping and measures parsing inside the timer. Older raw reports are retained as development evidence, not interchangeable trials for selecting the most attractive latency.

Configuration was exploratory after viewing the initial failures. The twelve-record results are **not held-out generalization evidence**. The four configuration cases and their observations are published in `results/refund-configuration.json`. No threshold was tuned on the twelve records.

The machine was a normal developer workstation, not an isolated benchmark host. Shape compilation, thermal state, and system activity can affect latency. First-call results are separate but warmed-model runs can still include previously unseen shapes. No measured energy, downstream job savings, peak memory, or confidence interval is claimed.
