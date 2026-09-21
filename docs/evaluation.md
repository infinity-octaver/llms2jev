# Workload evaluation protocol

The concrete decision is whether a support ticket can be routed automatically at an acceptable error cost. Unit tests establish arithmetic and execution contracts. A labeled, held-out workload must establish useful model behavior.

## Freeze the experiment

Record the dataset revision and split method, model and tokenizer revisions, runtime and dependency versions, hardware, exact label strings, rubric revision, normalization policy, batch size, and context limits. Identify private renderer revisions using opaque experiment IDs; store renderer content only in access-controlled experiment records.

Use a validation split to select configuration and thresholds. Reserve a test split for the final comparison. Keep related customer conversations in one split to avoid leakage. Use the same examples and candidate definitions for each approach, and record invalid or unsupported requests instead of silently dropping them.

## Measure the application decision

| Use case | Required observations |
| --- | --- |
| Ticket routing (`Choice`) | Accuracy, per-class precision/recall, confusion matrix, and abstention coverage versus accepted-decision error |
| Rubric evaluation (`Score`) | MAE against adjudicated levels, per-level error, and sensitivity to the assumed equal spacing between levels |
| Condition detection (`Noul`) | Brier score, log loss with the clipping rule recorded, reliability bins, precision/recall at selected thresholds |
| Serving | Successful decisions/second, p50/p95 latency, peak memory, actual input/output tokens, and failure rate |
| Ollama capability | Fraction of candidates returning both exact labels, by model, state length, and question family |

For uncertainty, report sample counts and confidence intervals with a stated resampling unit. Do not treat multiple candidates from the same ticket as independent tickets. Report capability failures separately from incorrect decisions and include them when calculating useful end-to-end coverage.

## Compare alternatives

Compare binary scoring with a generated-label baseline outside the production scoring path. Hold the model, records, and answer definitions constant. Separate preprocessing, model work, and network latency. Report both cold and warmed runs. Sweep state length and candidate count; vary one configuration dimension at a time before exploring interactions.

`confidence` measures concentration after normalization. High concentration can occur when every candidate has weak absolute support. It must not be labeled calibrated correctness. Label-conditioned probabilities also discard total label mass in the vocabulary, and independent questions need not agree.

Select deployment thresholds using the application's cost of misrouting and the capacity for manual review. Re-evaluate after changing models, labels, rubrics, rendering, or normalization. No measured accuracy, calibration, or throughput result is claimed by this repository's synthetic tests.

## Real local runs

Release validation on 2026-09-21 used the built 0.1.0 wheel in a separate Python 3.12.7 environment, not an editable source import. Hardware: Apple M4, 24 GB unified memory; macOS; MPS, float32, four CPU threads. Installed runtime dependencies were torch 2.14.0 and transformers 5.17.0; the repository's locked unit-test environment used torch 2.11.0 and transformers 5.8.1.

The canonical experiment uses Qwen/Qwen2.5-0.5B-Instruct revision `7ae557604adf67be50417f59c2c2f167def9a775`, an explicit refund-only example renderer, `Yes`/`No` labels, and a fixed threshold of 0.5. The configuration was selected exploratorily after initial failures, using four separate examples. The twelve benchmark records are hand-authored smoke data, not a held-out quality evaluation. There are three repetitions per record and method; repeated predictions do not increase the unique sample size.

| Method | Median ms | p95 ms | Correct runs | Invalid outputs |
| --- | ---: | ---: | ---: | ---: |
| binary | 89.29 | 126.62 | 24/36 | 0 |
| binary_full_logits | 109.06 | 220.38 | 24/36 | 0 |
| label | 103.45 | 134.86 | 24/36 | 0 |
| json | 890.13 | 1438.41 | 18/36 | 0 |

The binary, full-projection ablation, and generated-label methods all got the same 8/12 unique records correct. Binary precision and recall were both 4/6. JSON got 6/12 correct after permitting a single Markdown JSON fence; it is prompted generation, not constrained decoding. Shape failures and incorrect decisions remain in the observations. Comparing JSON latency does not establish equal-quality savings.

The measured native projection change reduced median time by 18.1% (109.06 → 89.29 ms). The identical-prompt, one-token baseline took 103.45 ms: scoring used 13.7% less time. The projection ablation changed no decisions across 36 pairs; the largest absolute probability difference was 0.000011355 due to native tensor computation with different projection shapes. Tiny CPU model regression tests separately check batch invariance and numerical agreement to six decimal places. Bitwise equality across shapes/devices is not promised.

Shared model load took 5.08 s. The first binary call took 298.02 ms; the first calls for full projection, label generation, and JSON were 66.87, 81.65, and 706.36 ms. These are sequential first-method calls with shared initialized weights, **not independent cold process startups**. Warmed-model measurements still include preparation, synchronization, and any previously unseen tensor shapes. No prefix/KV cache persists between records. Per-method execution order rotates. The host was a developer workstation, not an isolated performance lab.

[Raw canonical report](../benchmarks/results/m4-qwen2.5-0.5b-configured.json) · [Dataset](../benchmarks/refund_cases.json) · [Configuration observations](../benchmarks/results/refund-configuration.json) · [Reproduction](../benchmarks/README.md).

### Failures retained

- Default rendering and lowercase labels scored all twelve records positive with Qwen3-0.6B and Qwen2.5-0.5B-Instruct: 6/12 correct. The Qwen3 revision was `c1899de289a04d12100db370d81485cdf75e47ca`. CPU and MPS diagnostic checks both reproduced the issue. Label preference and prompt formulation matter; changing the execution kernel alone cannot repair semantic errors.
- The initial Qwen2.5 generated-label baseline rejected capitalized `Yes`. The final parser accepts label case, and the configured run uses matching `Yes`/`No` labels. Earlier raw observations are retained and identified as development runs.
- Strict JSON parsing rejected code fences. The canonical baseline accepts that wrapper and includes parsing in its timer; the strict run is also retained. It does not search arbitrary prose for answers.
- Ollama 0.30.11 with `llama3.2:1b` (Q8_0, model digest recorded in the [smoke report](../benchmarks/results/ollama-smoke.json)) completed all seven candidates with 817 input and seven output tokens. It chose billing for a delivery request. This establishes live API compatibility only, not task quality or speed.
- The [actual-run video](assets/local-inference.mp4) preserves a missed refund request, two correct negative decisions, their actual per-call timings, and token counts. It captures real subprocess output at wall-clock speed; [timestamps](assets/local-inference.json) and capture code are published. It is a separate short run, not an animation of the benchmark medians.

This evidence supports a bounded execution improvement and demonstrates installability. It does not support unattended refund automation, calibrated probabilities, universal speedup, or downstream cost reduction. Long-context/candidate-count sweeps, a genuinely held-out dataset, constrained-JSON baselines, and downstream application measurements remain open.
