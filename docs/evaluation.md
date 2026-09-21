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
