"""Evaluate reusable ticket-triage rules with a local Transformers model."""

import argparse

from llm2jev import Choice, LLM2Jev, Noul, Score, TransformersRuntime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    args = parser.parse_args()
    with TransformersRuntime(args.model_path) as runtime:
        triage = LLM2Jev(runtime=runtime, model_identity=runtime.identity).bind(
            model=args.model_path,
            questions={
                "department": Choice(
                    instructions="Which department should handle this request?",
                    criteria={"shipping": "Delivery and tracking", "billing": "Charges and payments", "technical": "Product faults"},
                ),
                "urgency": Score(
                    instructions="How urgent is this request?",
                    criteria=["Routine", "Needs prompt attention", "Immediate action needed"],
                ),
                "delivery": Noul(instructions="Is this a delivery issue?"),
            },
        )
        print(triage.evaluate(state="My package has not arrived. Please check delivery.").to_json(indent=2))


if __name__ == "__main__":
    main()
