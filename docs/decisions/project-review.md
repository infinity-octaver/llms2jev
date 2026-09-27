# Project review: correctness, originality, and workload value

Review date: 2026-09-21. Scope: the current working tree, including its application and runtime boundaries. Three independent review tracks inspected application/domain/transport behavior, runtimes and scoring, and primary sources for prior work. This review changes documentation; the implementation defect below remains open.

> Release validation follow-up: right padding now fixes batch-dependent absolute positions, and models that explicitly expose `logits_to_keep` use a reduced tail projection. The original observations below are retained as historical review evidence. See [real local runs](../evaluation.md#real-local-runs) for measured outcomes and remaining model-quality failures.

## Findings, in priority order

### P2 — Left-padding can make a decision depend on other inputs in its batch

**Open correctness defect.** In [TransformersRuntime](../../src/llms2jev/runtime/transformers/runtime.py), lines 106–126, tokenization preserves padding behavior and model forwarding includes input IDs and an attention mask but no padding-aware positions. Reading the final nonpadding logits handles output selection, not positional encoding. With learned absolute positions, adding left padding changes the positions of the actual input tokens.

A randomly initialized tiny GPT-2, constructed locally with seed 5, scored the same short input at `0.5036391616` alone and `0.4947383702` when left-padded beside a longer input. This crosses a 0.5 decision threshold. It demonstrates batch-dependent execution, not a model-quality result. The issue affects models/templates with this position behavior; it is not evidence that every supported architecture fails.

The existing [tensor test](../../tests/runtime/test_transformers_scoring.py), `test_variable_length_batches_use_final_nonpadding_logits`, supplies artificial logits. It checks which position is read but cannot detect a positional-encoding error.

The fix should establish one padding/position policy at the Transformers boundary. For this forward-only path, explicit right padding is a candidate; alternatively, use verified model-appropriate position IDs. Verify that scoring alone and in a variable-length batch agrees within numerical tolerance using an actual tiny model, while retaining the final-nonpadding selection checks. Do not make application rules compensate for batch-dependent scores.

Reproduce from the repository root with the optional Transformers dependencies installed. Observed versions: torch 2.11.0, transformers 5.8.1. No model files or downloads are used:

```python
import torch
from transformers import GPT2Config, GPT2LMHeadModel
from unittest.mock import Mock, patch
from llm2jev import TransformersRuntime

torch.manual_seed(5)
model = GPT2LMHeadModel(GPT2Config(
    vocab_size=20, n_positions=16, n_embd=16,
    n_layer=1, n_head=2, pad_token_id=0,
)).eval()
tokenizer = Mock()
tokenizer.pad_token_id = 0
tokenizer.encode.side_effect = lambda label, **kwargs: [2 if label == "yes" else 1]
tokenizer.apply_chat_template.side_effect = lambda messages, **kwargs: messages[-1]["content"]
tokenizer.side_effect = [
    {"input_ids": torch.tensor([[3, 4]]),
     "attention_mask": torch.tensor([[1, 1]])},
    {"input_ids": torch.tensor([[0, 0, 3, 4], [3, 4, 5, 6]]),
     "attention_mask": torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])},
]
with patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer), patch(
    "transformers.AutoModelForCausalLM.from_pretrained", return_value=model,
):
    with TransformersRuntime("random-tiny-gpt2", device="cpu") as runtime:
        short = ({"role": "user", "content": "short"},)
        long = ({"role": "user", "content": "long"},)
        alone = runtime.score(model="x", prompts=[short]).yes_probabilities[0]
        batched = runtime.score(model="x", prompts=[short, long]).yes_probabilities[0]
        print({"alone": alone, "left_padded_batch": batched})
```

### Capacity limit — Zero decoding still permits expensive input work

[TransformersRuntime](../../src/llms2jev/runtime/transformers/runtime.py) obtains full model logits before selecting the last position and binary labels. The logits tensor alone scales as `batch × sequence_length × vocabulary × bytes_per_value`. A hypothetical batch of 8, sequence length 8,192, vocabulary 128,000, and two-byte values requires approximately 15.6 GiB for that tensor, before weights and other allocations. This is an analytical size calculation, not a measured memory benchmark; actual output dtype and shapes depend on the model.

Each candidate also repeats the input. Binding stores a compiled rule plan, and execution shares an immutable Python state snapshot, but these savings do not remove tokenizer or prefill work. Ollama submits candidates sequentially; async I/O and lifecycle serialization do not make them parallel. There is no token-budget admission or cross-record batching policy.

For long-document classification, first measure candidate count, input length, batch size, logits memory, and actual job cost. A last-position projection optimization or batching change should follow a demonstrated bottleneck and explicit provider capability, rather than assuming all models support the same forward signature.

### Evidence gap — Useful quality and savings have not been established

The repository has no real-model benchmark establishing classification accuracy, probability calibration, latency improvement, or execution cost reduction. Deterministic and tensor tests cannot supply that evidence. The [evaluation protocol](../evaluation.md) now specifies a refund-filter experiment and a queue-assignment experiment, optimized baselines, negative cases, and failure accounting.

The strongest initial hypothesis is a single predicate over short records that avoids expensive downstream work. The weakest blanket claim is that any typed answer is cheaper than generation: many candidates over long inputs may repeat more work than a one-pass generated label or structured answer.

## Reviewed behavior and its practical limits

| Area | Verified implementation | Remaining boundary |
| --- | --- | --- |
| Domain and wire values | Validated questions, finite JSON, explicit serialization, typed answers | Jev-style local contract; no external conformance suite |
| Application lifecycle | Reusable immutable rules, per-call state snapshots, shared sync/async prepare/finish path | Streams are ordered and sequential; first error ends iteration |
| Probability assembly | Explicit binary normalization, Choice/Score assembly, expected rubric indices | Concentration is not calibrated correctness; no automatic abstention or joint constraints |
| Runtime ownership | Independent providers, scoring contracts, explicit shutdown states and synchronization | Evaluators borrow runtimes; external Ollama daemon/model lifetime stays external |
| HTTP and privacy | Shared evaluator, model checks, route-local sanitized errors and optional authentication | Liveness does not establish scoring readiness; provider compatibility remains deployment-specific |
| Repository structure | Recursive dependency guards, mirrored tests, optional runtime imports, package construction | Software boundary checks do not verify trained-model behavior |

No additional reproducible contract violation was found in the reviewed core/application/inference/transport/serving paths. That is a bounded review result, not proof of defect-free operation.

Two semantic limits were reproduced directly: raw supports `[0.009, 0.001]` and `[0.9, 0.1]` both yield confidence `0.8`; all-zero Choice support yields a uniform distribution and the first option. Also, differently named question IDs with an otherwise empty `Noul()` produce the same prompt: IDs are result keys, not predicates. Applications must provide instructions or criteria.

The [Ollama chat API](https://docs.ollama.com/api/chat) exposes generated-token logprobs. The adapter requests one token, requires both exact labels, and ignores generated answer text. Transformers uses zero generated tokens. Neither property proves semantic correctness or grants immunity to prompt injection.

## Originality and defensible contribution

The prior-art check used primary project sources, not an exhaustive literature or patent search:

- [TypeSafe's Jev launch](https://typesafe.ai/blog/introducing-system-one-models-and-jev) supplies the typed-decision motivation and describes a distinct architecture, training method, and sampler. Its performance claims belong to its own service and evaluations.
- [TypeSafe's System One Adapter](https://github.com/typesafe-ai/system-one-adapter-python) already adapts LLM APIs to this interface through generated structured answers. Interface adaptation alone cannot support a first-of-its-kind claim.
- [Qwen3-Reranker](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) explicitly uses yes/no next-token logits for relevance scoring. Binary scoring is an established technique.
- [LOTUS](https://github.com/lotus-data/lotus) already provides semantic data operators and execution optimizations. This repository currently implements a per-record decision primitive, not a relational engine.

The defensible contribution is the integration of reusable Jev-style rules with binary token-score execution and deterministic typed assembly through shared runtime contracts. Compared with generated-answer adaptation, it changes how answers and probabilities are obtained. Compared with a reranker example, it provides domain objects, rule/state lifetimes, resource ownership, and Python/HTTP integration. These are useful engineering properties for repeating business predicates without duplicating orchestration.

Current evidence does not establish a new scoring algorithm, learned model, calibrated predictor, or systems performance result. A stronger technical claim would require a reproducible quality–latency–cost result, including workloads where the approach loses, and an explanation of which execution change causes the improvement.

## Value and next work, driven by applications

1. Resolve batch-dependent scoring before comparing affected model families.
2. Label refund requests and evaluate a semantic filter at a predefined recall target. Include the downstream cost it avoids, the records it misses, and review workload.
3. Evaluate four-queue assignment with explicit overlap ownership. Compare 2,000 candidate evaluations for 500 records against a minimal generated-label baseline, not just verbose reasoning.
4. Publish input-length/candidate-count and filter-pass-rate sweeps. Count missing labels, context failures, and OOMs; report useful completed decisions rather than successful-request latency alone.
5. Use those results to choose the next implementation work: provider-specific logits optimization, token admission, or cross-record batching only where the workload justifies it.

The README now follows this sequence: application need, concrete semantic operations, runnable API, saved and repeated work, failing workloads, probability limits, and prior work. Performance claims remain hypotheses until the workload evidence exists.

## Verification

The full suite passed: **147 tests**, including CPU tensor tests, with no skips in this environment. Recursive source/test compilation, mypy over 38 source files, the deterministic example, and source/wheel construction passed. The separate tiny-model reproduction above reveals an issue not covered by that passing suite.

No production model quality, GPU performance, live Ollama compatibility, external Jev conformance, or browser/email integration benchmark was run. Those remain separate evaluation work.
