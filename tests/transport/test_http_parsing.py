"""Framework-free request-decoding contracts at the external JSON boundary. Tests cover all
discriminators and malformed envelope shapes while relying on domain constructors for
content validation.
"""
import unittest

from llms2jev import Choice, Noul, Score
from llms2jev.transport.parsing import parse_request


class SystemOneRequestParsingTests(unittest.TestCase):
    # Wire discriminators must select the correct domain constructors without importing a serving
    # framework.
    def test_parses_all_question_types(self) -> None:
        request = parse_request({
            "state": {"message": "Package delayed"},
            "model": "local-model",
            "questions": {
                "department": {
                    "type": "choice",
                    "instructions": "Which department?",
                    "criteria": {"shipping": "Delivery", "billing": None},
                },
                "urgency": {
                    "type": "score",
                    "instructions": "How urgent?",
                    "criteria": ["low", "high"],
                },
                "delivery": {
                    "type": "noul",
                    "instructions": "Is this about delivery?",
                },
            },
        })

        self.assertIsInstance(request.questions["department"], Choice)
        self.assertIsInstance(request.questions["urgency"], Score)
        self.assertIsInstance(request.questions["delivery"], Noul)
        self.assertEqual(request.model, "local-model")

    # Envelope and discriminator admission must reject malformed payload families consistently.
    def test_rejects_missing_and_malformed_fields(self) -> None:
        invalid = (
            [],
            {"model": "model", "questions": {"check": {"type": "noul"}}},
            {"state": "text", "model": "model", "questions": []},
            {
                "state": "text",
                "model": "model",
                "questions": {"check": {"type": "unknown"}},
            },
            {
                "state": "text",
                "model": "model",
                "questions": {"check": {"type": "choice", "criteria": []}},
            },
        )
        for payload in invalid:
            with self.subTest(payload=payload), self.assertRaises((TypeError, ValueError)):
                parse_request(payload)

