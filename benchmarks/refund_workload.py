"""Explicit configuration for the refund smoke workload, not a general renderer."""
from llm2jev import BinaryQuestion, ChatPrompt

PREDICATE = "Does the customer explicitly request a refund or repayment in this message?"


def refund_prompt(text: str, *, json_output: bool = False) -> ChatPrompt:
    instruction = (
        'Return only a JSON object with a boolean field "refund". Do not use Markdown or code fences.'
        if json_output else "Reply with only Yes or No."
    )
    return ({"role": "user", "content": f"Customer message: {text}\n{PREDICATE}\n{instruction}"},)


class RefundPromptRenderer:
    def render(self, question: BinaryQuestion) -> ChatPrompt:
        if (question.candidate != "true" or question.condition is not None
                or question.objective != PREDICATE or not isinstance(question.context, str)):
            raise ValueError("This example renderer only supports the configured text refund predicate")
        return refund_prompt(question.context)
