# Binary candidate scoring

The inference path reads next-token binary label scores. Transformers is prefill-only; Ollama requires one generated token to expose the same position through its public logprobs API. One Choice option, Score level, or Noul alternative becomes one binary candidate. A renderer produces a chat prompt, a runtime reads the next-token label scores, and the assembler constructs typed answers.

## Compiling and binding

The application owns a `RuleCompiler` that produces an immutable `DecisionPlan` when rules are bound. Each plan contains ordered decision groups and criterion specifications, with no input state. During evaluation, `CandidateProbe` views attach one shared state snapshot for the encoder. Consumers use `bind()` to compile reusable rules; the package no longer exposes separate compile/materialize/assemble helper entry points.

`DecisionProjector` owns the configured `DistributionPolicy` and maps one `BinaryScores` value back through the captured plan. It does not recompile the caller's request or attempt to align a second independently supplied task sequence. `RelativeSupport` retains the defined L1 probability policy, including the uniform all-zero case.

Compilation does not tokenize, run the model, or guarantee prefix-cache reuse. Rendering is an internal policy; its field layout and instruction text are not protocol commitments and are not published as an operational specification.

## Scoring boundaries

Shared score protocols live in contracts.py. Runtimes receive chat prompts and return one normalized P(yes) per prompt in order. Label strings must encode to distinct single tokens. Built-in default rendering shares those label strings; custom renderers must express the same label semantics.

Transformers handles prompt batches and reads logits at each row's last nonpadding token, with zero output tokens. Ollama sends one non-streaming chat request per candidate, disables thinking, requests one token and the top 20 logprobs, and normalizes exact yes/no tokens from that position. Missing labels are capability errors, never zero probabilities. Sync and async adapters share the wire policy and response validation. Actual Ollama token counts are accumulated; absent usage stays unknown. Probability count and range checks happen before answer assembly.

The one-token Ollama path is an explicit exception to strict prefill-only execution. Generated answer text is ignored. It does not provide arbitrary label-token lookup, and both selected labels must appear in the returned alternatives or selected token. Case/whitespace variants are not merged. See the [official chat API](https://docs.ollama.com/api/chat) for logprob fields.

## Evaluation requirements

Compare the binary path with a generated-label baseline on the same model, data, and candidate definitions. Measure routing accuracy, Score error, Noul calibration, automatic-processing coverage versus error rate, latency, and memory. Vary state length and candidate count. Record model, tokenizer, label strings, prompt configuration, and normalization strategy.

Independent binary support followed by L1 normalization does not imply calibrated correctness. The algorithm also does not preserve full-vocabulary label mass, enforce ordinal consistency, or jointly solve multiple questions. These limits must remain visible in application threshold design.
