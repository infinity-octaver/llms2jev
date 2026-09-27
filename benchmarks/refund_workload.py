"""Explicit prompt configuration for the recorded refund-detection workload. This encoder
intentionally accepts only its declared predicate and true candidate, so unrelated rules
cannot silently inherit benchmark-specific wording. Shared prompt construction keeps the
generation baselines comparable.
"""
from llms2jev import CandidateProbe, ChatPrompt

PREDICATE = "Does the customer explicitly request a refund or repayment in this message?"


# Keep benchmark task wording shared while making label and JSON output constraints explicit.
def refund_prompt(text: str, *, json_output: bool = False) -> ChatPrompt:
    instruction = (
        'Return only a JSON object with a boolean field "refund". Do not use Markdown or code fences.'
        if json_output else "Reply with only Yes or No."
    )
    return ({"role": "user", "content": f"Customer message: {text}\n{PREDICATE}\n{instruction}"},)


class RefundProbeEncoder:
    # Reject unrelated candidate definitions so a workload-specific encoder cannot silently ignore
    # caller intent.
    def encode(self, question: CandidateProbe) -> ChatPrompt:
        if (question.candidate != "true" or question.condition is not None
                or question.objective != PREDICATE or not isinstance(question.context, str)):
            raise ValueError("This example encoder only supports the configured text refund predicate")
        return refund_prompt(question.context)
