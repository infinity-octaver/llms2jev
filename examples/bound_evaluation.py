"""Run reusable decision rules with a deterministic model-free runtime."""

from llm2jev import BinaryScores, Choice, LLM2Jev, Noul


class FixtureRuntime:
    def score(self, *, model, prompts):
        if len(prompts) != 3:
            raise ValueError("this fixture expects exactly three candidates")
        return BinaryScores(yes_probabilities=[0.8, 0.2, 0.9])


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
