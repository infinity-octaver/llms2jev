"""Model-free walkthrough of binding a rule set and evaluating multiple records. A
deterministic scoring fixture makes execution ownership and output shape visible without
downloads. Its numbers are synthetic examples, not model quality or performance
measurements.
"""

from llms2jev import BinaryScores, Choice, LLM2Jev, Noul


class FixtureRuntime:
    # Supply deterministic evidence for the walkthrough; these values demonstrate shape and are
    # not model predictions.
    def score(self, *, model, prompts):
        if len(prompts) != 3:
            raise ValueError("this fixture expects exactly three candidates")
        return BinaryScores(yes_probabilities=[0.8, 0.2, 0.9])


# Bind reusable rules once, consume a small record stream, and show explicit machine-readable
# responses.
def main() -> None:
    evaluator = LLM2Jev(runtime=FixtureRuntime()).bind(
        model="fixture",
        questions={
            "department": Choice(criteria={"shipping": "Delivery", "billing": "Payments"}),
            "delivery": Noul(instructions="Is this a delivery issue?"),
        },
    )
    for response in evaluator.iter_evaluate(["My package has not arrived.", "Please check delivery."]):
        print(response.to_json(indent=2))


if __name__ == "__main__":
    main()
