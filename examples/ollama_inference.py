"""Local Ollama workflow showing borrowed evaluators inside an owned client lifetime. The
application names the served model and supplies reusable questions; the adapter verifies
real label logprobs. Running this example requires a compatible external Ollama server
and model.
"""

import argparse

from llms2jev import Choice, JevRequest, LLM2Jev, Noul, OllamaRuntime, Score


# Resolve the local server model, own its client lifetime, and evaluate a bound set of triage
# questions.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Model already installed in Ollama")
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument("--yes-label", default="yes")
    parser.add_argument("--no-label", default="no")
    args = parser.parse_args()
    request = JevRequest(
        state="My package has not arrived. Please check delivery.",
        model=args.model,
        questions={
            "delivery": Noul(instructions="Is this a delivery issue?"),
            "department": Choice(
                instructions="Which department should handle this request?",
                criteria={"shipping": "Delivery", "billing": "Payments", "technical": "Product faults"},
            ),
            "urgency": Score(
                instructions="How urgent is this request?", criteria=["Routine", "Prompt attention", "Immediate action"],
            ),
        },
    )
    with OllamaRuntime(
        args.model, host=args.host, yes_label=args.yes_label, no_label=args.no_label,
    ) as runtime:
        response = LLM2Jev(runtime=runtime, model_identity=runtime.identity).evaluate(request)
        print(response.to_json(indent=2))


if __name__ == "__main__":
    main()
