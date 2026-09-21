# LLM2Jev — Typed decisions from local token scores

**Evaluate predefined questions without generating an answer document.** LLM2Jev compiles `Noul`, `Choice`, and `Score` questions into binary candidates, reads label-token scores, and assembles Jev-style typed answers in Python.

A concrete use case is filtering support messages for refund requests before a more expensive downstream step. Applications own thresholds and actions. The library supplies the scoring and typed-answer interface, not a trained refund detector.

## Does it actually make local inference faster?

**In the measured configuration, yes—by a modest amount against one-token generation. It is not a general acceleration switch, and the tested small model is not accurate enough for unattended refund decisions.**

Measured wheel `llm2jev==0.1.0` (identical scoring code in 0.1.1); Apple M4, 24 GB RAM; Qwen2.5-0.5B-Instruct; MPS, float32; 12 hand-authored English records × 3 repetitions. The configured predicate uses `Yes`/`No` and the explicit example renderer. The one-token baseline uses the same prompt. Timings include tokenization, model execution, synchronization, and output handling; model loading is excluded.

| Method | Median / p95 per record | Correct unique records | Generated tokens / record |
| --- | ---: | ---: | ---: |
| LLM2Jev, native tail logits | **89.3 / 126.6 ms** | 8/12 | **0** |
| LLM2Jev, original full logits | 109.1 / 220.4 ms | 8/12 | 0 |
| Greedy one-token label | 103.4 / 134.9 ms | 8/12 | 1 |
| Generated JSON, fence-aware parser | 890.1 / 1,438.4 ms | 6/12 | 13 |

Tail projection reduced median scoring time by **18.1%** versus full logits (1.22×), and this scoring path took **13.7% less time** than one-token generation (1.16×). JSON was slower **and less accurate** here; that comparison does not establish equal-quality application savings. It is prompted JSON, not grammar-constrained decoding.

![Measured latency and correctness, including the shortest generated-label baseline](https://raw.githubusercontent.com/Qingbolan/llm2jev-releases/v0.1.1/docs/assets/benchmark-local.png)

These are smoke measurements, not a held-out quality study. The configured binary path missed two of six refund requests and incorrectly accepted two of six negative records. Default rendering with lowercase labels scored every record positive with both tested small Qwen models. No calibration, downstream savings, energy reduction, or universal speedup is claimed. [Raw observations, configuration failures, and reproduction commands](https://github.com/Qingbolan/llm2jev-releases/tree/v0.1.1/benchmarks).

## Watch the actual run

[![Actual installed-wheel run, including an incorrect refund decision](https://raw.githubusercontent.com/Qingbolan/llm2jev-releases/v0.1.1/docs/assets/local-inference-poster.png)](https://github.com/Qingbolan/llm2jev-releases/raw/refs/tags/v0.1.1/docs/assets/local-inference.mp4)

[Play/download the 13-second MP4](https://github.com/Qingbolan/llm2jev-releases/raw/refs/tags/v0.1.1/docs/assets/local-inference.mp4). This records a real subprocess at wall-clock speed, including model loading, real probabilities, measured per-call times, and expected versus predicted decisions. Its three demo timings are a separate run from the repeated benchmark. [Timestamped output](https://github.com/Qingbolan/llm2jev-releases/blob/v0.1.1/docs/assets/local-inference.json).

## Install and run

Python 3.10+:

```bash
pip install 'llm2jev[transformers]==0.1.1'
```

Download weights explicitly once; inference loads local files only:

```python
from huggingface_hub import snapshot_download

model_path = snapshot_download(
    "Qwen/Qwen2.5-0.5B-Instruct",
    revision="7ae557604adf67be50417f59c2c2f167def9a775",
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
)
```

The following configuration reproduces the demonstrated predicate. The renderer is deliberately limited to this example; it is not a general Choice/Score renderer.

```python
from llm2jev import LLM2Jev, Noul, TransformersRuntime

predicate = "Does the customer explicitly request a refund or repayment in this message?"

class RefundRenderer:
    def render(self, question):
        if (question.candidate != "true" or question.condition is not None
                or question.objective != predicate
                or not isinstance(question.context, str)):
            raise ValueError("This renderer only supports the text refund predicate")
        return ({"role": "user", "content": (
            f"Customer message: {question.context}\n{predicate}\n"
            "Reply with only Yes or No."
        )},)

# Use "cpu" or "cuda" on other machines. MPS is explicit on Apple Silicon.
with TransformersRuntime(model_path, device="mps", dtype="float32",
                         yes_label="Yes", no_label="No") as runtime:
    refund = LLM2Jev(runtime=runtime, renderer=RefundRenderer()).bind(
        model=runtime.identity.name,
        questions={"refund": Noul(instructions=predicate)},
    )
    response = refund.evaluate(state="When will my order arrive?")
    print(response.to_json(indent=2))
```

The recorded demo returned `P(refund) ≈ 0.391788` for that message, with 58 input tokens and zero output tokens. Numerical results can vary by device and dependency version. A fixed threshold of 0.5 is used for the smoke comparison; select application thresholds on labeled validation data before deployment.

For Ollama, install `llm2jev[ollama]` and use a running model server. A real `llama3.2:1b` mixed request completed with 817 input and 7 output tokens, but misrouted the delivery message; successful API execution alone does not establish correctness. [Ollama guide](https://github.com/Qingbolan/llm2jev-releases/blob/v0.1.1/docs/guides/ollama.md) · [Python API](https://github.com/Qingbolan/llm2jev-releases/blob/v0.1.1/docs/guides/python.md) · [HTTP service](https://github.com/Qingbolan/llm2jev-releases/blob/v0.1.1/docs/guides/http.md).

## What is saved, and what still costs work?

```text
Generated answer: input → prefill → decode label/JSON → parse
LLM2Jev:         input → candidate prefills → label scores → typed answer
```

Transformers generates zero tokens. For models exposing native `logits_to_keep`, it projects only the required tail positions instead of every input position. Right padding preserves absolute token positions across batches. Models without native selection still require full logits. Ollama requests one token per candidate to obtain exact label logprobs, reports actual usage, and rejects missing labels.

Each Choice option or Score level adds a candidate. Instructions-only Noul needs one. **500 messages × 4 categories still means 2,000 candidate prefills.** Binding reuses rules; it does not cache model prefixes. Long inputs, many candidates, or a short generated-label baseline can erase the benefit. Filtering saves downstream work only when its cost is repaid by the calls avoided, at acceptable recall.

Typed output guarantees shape, not correctness. Binary probabilities condition on the selected label tokens. Choice/Score confidence measures distribution concentration, not calibrated accuracy; there is no automatic abstention. Score assumes equally spaced rubric levels. [Protocol semantics](https://github.com/Qingbolan/llm2jev-releases/blob/v0.1.1/docs/concepts.md).

## Scope and verification

Inspired by [TypeSafe's Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev), the library combines reusable typed rules with established binary token scoring. It is independent of TypeSafe and does not reproduce Jev's model or performance claims.

The release passed 148 unit/tensor tests, recursive compilation, type checking, wheel/source builds, isolated installation, real Transformers inference, and an Ollama smoke request. Quality and scaling remain application evaluation work. The release branch contains the validated implementation; concurrent workspace architecture migrations were excluded.

[Evaluation details](https://github.com/Qingbolan/llm2jev-releases/blob/v0.1.1/docs/evaluation.md) · [Architecture](https://github.com/Qingbolan/llm2jev-releases/blob/v0.1.1/docs/architecture.md) · [Implementation plan](https://github.com/Qingbolan/llm2jev-releases/blob/v0.1.1/docs/implementation-plan.md) · [MIT license](https://github.com/Qingbolan/llm2jev-releases/blob/v0.1.1/LICENSE)
