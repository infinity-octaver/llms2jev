# Bind reusable rules

A routing service usually applies the same rules to many messages. `bind()` validates and snapshots those rules once. Each evaluation supplies a new state; it reuses the candidate structure without loading another model.

```python
from llm2jev import Choice, LLM2Jev, Noul, Score, TransformersRuntime

model_path = "/path/to/model"
with TransformersRuntime(model_path, device="cpu", batch_size=8) as runtime:
    engine = LLM2Jev(runtime=runtime, model_identity=runtime.identity)
    triage = engine.bind(
        model=model_path,
        questions={
            "department": Choice(
                instructions="Which department should handle this request?",
                criteria={
                    "shipping": "Delivery, tracking, or missing packages",
                    "billing": "Charges, invoices, or payments",
                    "technical": "Product faults or technical support",
                },
            ),
            "urgency": Score(
                instructions="How urgent is this request?",
                criteria=["Routine inquiry", "Needs prompt attention", "Immediate action needed"],
            ),
            "delivery": Noul(instructions="Is this a delivery issue?"),
        },
    )
    response = triage.evaluate(state="My package has not arrived.")
    print(response.to_json(indent=2))

    for result in triage.iter_evaluate(["My card was charged twice.", "The app will not open."]):
        print(result.choices["department"].choice)
```

The rules above produce seven binary tasks per state. `iter_evaluate()` consumes inputs lazily, preserves order, and stops on the first error. It executes one state at a time; it does not perform cross-request batching or automatic retries.

Changing the original question dictionaries does not change a bound evaluator. Bind again to update rules. Evaluators borrow the runtime; the caller controls its lifetime. Owned runtimes serialize scoring and shutdown so that closing waits for active scoring to finish.

Transformers selects CUDA when available and otherwise CPU; the example explicitly selects CPU. On Apple Silicon, select `device="mps"` explicitly; the default remains CPU when CUDA is unavailable. You can set `device`, `dtype`, and `batch_size`, or run the CLI example:

```bash
uv run --extra transformers python examples/transformers_inference.py --model-path /path/to/model
```

## Evaluate dynamic requests

When questions vary per request, the existing API remains available:

```python
from llm2jev import JevRequest, LLM2Jev, Noul, TransformersRuntime

model_path = "/path/to/model"
request = JevRequest(
    state="My package has not arrived.",
    model=model_path,
    questions={"delivery": Noul(instructions="Is this a delivery issue?")},
)
with TransformersRuntime(model_path) as runtime:
    response = LLM2Jev(runtime=runtime).evaluate(request)
```

Without `model_identity`, the Python service preserves the existing behavior: `request.model` is a label passed to the runtime and echoed into the response. It does not switch the loaded model. For checked model names, pass `runtime.identity` or an explicit alias configuration:

```python
from llm2jev import LLM2Jev, ModelIdentity

engine = LLM2Jev(
    runtime=runtime,
    model_identity=ModelIdentity(name=runtime.identity.name, aliases=("local-model",)),
)
```

Unknown model names then fail before scoring. Third-party runtimes only need the `score(model=..., prompts=...)` protocol; they do not need to implement identity metadata.
