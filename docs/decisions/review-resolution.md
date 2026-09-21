# Review resolution

This document records the implemented architectural review findings and remaining limits.

| Finding | Resolution | Verification |
| --- | --- | --- |
| Invalid Choice reached scoring and became an unhandled HTTP error | Executable rule validation now runs during binding, before scoring; HTTP maps InvalidRequestError to 422 | Bound-service and real ASGI route tests |
| Score interpreted mapping keys as rubric levels | Score now requires an ordered sequence; HTTP rejects object rubrics | Domain and ASGI input tests |
| Rounded JSON changed probability values | Added lossless to_json and migrated examples; retained .json as the established display API | Distribution and small-probability round-trip tests |
| Mutable input could change assembly after scoring | Immutable rule/state snapshots; assembly never rereads the source request | Mutation during synchronous scoring and async await tests |
| JSON validation accepted NaN/Infinity | Shared JSON validation rejects non-finite floats | Valid serialization and invalid values at content boundaries |
| Request model labels could be mistaken for actual identity | Added explicit ModelIdentity validation and aliases; documented existing unchecked-label mode | Binding and HTTP model-name tests |
| Python and HTTP used separate orchestration | Both use EvaluationPipeline and the same rule compiler/assembler | Prompt/result parity and Ollama-backed app lifespan tests |
| Custom scoring labels could disagree with default prompts | Built-in renderer adopts runtime BinaryLabels and rejects explicit disagreement | Label configuration tests |
| Owned resources had no coordinated shutdown | Explicit lifecycle serializes scoring and close, including shutdown failure states | Threaded drain, idempotence, failure, and reentrancy tests |
| Documentation referenced absent or ignored design files | Added versioned English design/API documents and updated repository guidelines | Local-link and documentation checks |

Question/answer wire fields and evaluation behavior remain supported. Empty/single-option Choice construction remains available for low-level protocol use, but evaluation rejects it. Custom encoders receive read-only execution snapshots.

Confidence still measures normalized distribution concentration, not measured correctness. Real-model quality, threshold calibration, Ollama model/server compatibility, and throughput claims require workload experiments. Async model waiting is nonblocking, while preparation and tokenization remain synchronous CPU work. Streams are sequential rather than cross-request model batches.

See [architecture](../architecture.md) and the [implementation plan](../implementation-plan.md) for the delivered design and remaining evaluation work.
