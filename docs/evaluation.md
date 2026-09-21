# Workload evaluation protocol

The first concrete decision is whether a message explicitly requests a refund, so an application can filter a support archive before expensive downstream processing. A second workload assigns messages to support queues. Unit tests establish arithmetic and execution contracts. Labeled, held-out workloads must establish useful model behavior.

## Workloads and acceptance criteria

For the filter, label explicit refund requests, indirect wording, negation, quoted requests, ambiguous cases, and unrelated messages. Retain record IDs and adjudicate uncertain labels. Before examining test results, set the minimum acceptable recall and available review capacity. Report total pipeline cost and latency at that recall, including the predicate, retained-record processing, retries, and review. A lower token count with more missed refund requests does not satisfy the objective.

For queue assignment, use billing, delivery, technical, and other, with an explicit ownership policy for overlapping requests. A 500-record run produces 2,000 candidate evaluations. Report the fraction routed automatically and its error rate, together with time/cost for the complete job. This is a proposed experiment, not a reproduced benchmark.

For model routing, measure downstream task success and recovery costs, not agreement with tier names. A browser workload needs whole-task completion, action validity, step counts, and wall-clock time including page acquisition and execution; measuring the selector alone cannot establish an agent speedup.

## Freeze the experiment

Record the dataset revision and split method, model and tokenizer revisions, runtime and dependency versions, hardware, exact label strings, rubric revision, normalization policy, batch size, and context limits. Identify private renderer revisions using opaque experiment IDs; store renderer content only in access-controlled experiment records.

Use a validation split to select configuration and thresholds. Reserve a test split for the final comparison. Keep related customer conversations in one split to avoid leakage. Use the same examples and candidate definitions for each approach, and record invalid or unsupported requests instead of silently dropping them.

## Measure the application decision

| Use case | Required observations |
| --- | --- |
| Ticket routing (`Choice`) | Accuracy, per-class precision/recall, confusion matrix, and abstention coverage versus accepted-decision error |
| Rubric evaluation (`Score`) | MAE against adjudicated levels, per-level error, and sensitivity to the assumed equal spacing between levels |
| Condition detection (`Noul`) | Brier score, log loss with the clipping rule recorded, reliability bins, precision/recall at selected thresholds |
| Filter pipeline | Pass fraction, missed-positive rate, review rate, downstream calls avoided, and total cost/latency at the chosen recall |
| Serving | Successful decisions/second, p50/p95 latency, peak memory, actual input/output tokens, and failure rate |
| Ollama capability | Fraction of candidates returning both exact labels, by model, state length, and question family |

For uncertainty, report sample counts and confidence intervals with a stated resampling unit. Do not treat multiple candidates from the same ticket as independent tickets. Report capability failures separately from incorrect decisions and include them when calculating useful end-to-end coverage.

## Compare alternatives

Compare binary scoring with a generated-label baseline outside the production scoring path. Hold the model, records, and answer definitions constant. Include the shortest valid label and constrained structured output, with multiple questions answered in one call where supported. Treat verbose explanations or generated probability tables as separate baselines; beating those alone does not establish an advantage over optimized decision inference. Include keyword rules and an appropriate classifier or embedding approach where the workload permits. Specialized baselines may use different models; label those comparisons separately from same-model execution ablations.

Separate preprocessing, model work, and network latency. Report both cold and warmed runs, cache state, generated tokens, and reasoning settings. Sweep state length and candidate count; vary one configuration dimension at a time before exploring interactions. Candidate batching changes wall-clock execution but does not remove candidate prefills. Report hardware time or measured service charges as well as tokens; zero output tokens is not a cost measurement.

## Deliberately include losing workloads

| Dimension | Proposed experiment | Failure signal |
| --- | --- | --- |
| Input length × candidates | For Choice, cross approximately 128 / 2,048 / 8,192 input tokens with 2 / 4 / 16 / 64 options, within each model's supported context | Binary path slower, higher memory, or lower useful throughput than one-pass generation |
| Filter selectivity | Hold per-record difficulty comparable while varying pass fraction around 10% / 50% / 90% | Added predicate cost exceeds avoided downstream work |
| Category coverage | Include unsupported topics, overlapping owners, and inputs with little evidence | Confident forced choices; low acceptance accuracy despite concentration |
| Language and adversarial content | Negation, quoted requests, multilingual text, injected instructions, shifted domains | Quality/recall falls below the predefined budget |
| Provider capability | Measure exact label availability, overlong requests, and service failures without discarding them | Attractive latency reported only for a shrinking successful subset |
| Batch composition | Score the same input alone and beside longer inputs for supported model families | Prediction changes from padding/position handling rather than input content |
| Pair matching | Measure candidate retrieval plus scoring, including missed true matches | Shortlisting appears cheap only because relevant pairs are omitted |

The grid is an experiment specification, not a set of observations. Record infeasible/OOM configurations as outcomes rather than reducing batch size silently. Avoid claiming the same absolute probability across models. The open left-padding defect in the [project review](decisions/project-review.md) should be resolved before treating affected batched-model results as valid.

A filter's simplified compute cost per record is `F + s × D`, where `F` is filter cost, `s` the observed pass fraction, and `D` downstream cost under a constant-cost assumption. It beats processing all records only if `F < (1 - s) × D`. Real measurements must account for variation in retained-record cost, failures, and review. This is a cost hypothesis, not a quality guarantee.

## Probability and deployment policy

`confidence` measures concentration after normalization. High concentration can occur when every candidate has weak absolute support. It must not be labeled calibrated correctness. Label-conditioned probabilities also discard total label mass in the vocabulary, and independent questions need not agree.

Select deployment thresholds using the application's cost of misrouting and the capacity for manual review. Re-evaluate after changing models, labels, rubrics, rendering, or normalization. No measured accuracy, calibration, or throughput result is claimed by this repository's synthetic tests.
