"""Response-envelope and presentation contracts for downstream consumers.

Machine JSON is compared with the domain payload at full precision. Display
JSON is checked separately because its two-decimal policy is intentionally
lossy. Family views and usage counters are tested without requiring a model.
"""
import json
import unittest

from llms2jev import ChoiceAnswer, JevResponse, NoulAnswer, ScoreAnswer, Usage


class ResponseSerializationContracts(unittest.TestCase):
    # Family accessors filter mixed output without exposing a cached mutable index.
    def test_family_views_preserve_objects_and_cannot_remove_stored_answers(self):
        answers = {
            'route': ChoiceAnswer(choice='review', confidence=0.5, probabilities={'review': 0.75, 'defer': 0.25}),
            'priority': ScoreAnswer(score=0.4, confidence=0.2, legend={0: 'defer', 1: 'inspect'}, probabilities={0: 0.6, 1: 0.4}),
            'eligible': NoulAnswer(noul=0.875),
        }
        response = JevResponse(model='model-\u2713/v2', answers=answers, usage=Usage(input_tokens=37, output_tokens=0))
        self.assertEqual(response.choices, {'route': answers['route']})
        self.assertEqual(response.scores, {'priority': answers['priority']})
        self.assertEqual(response.nouls, {'eligible': answers['eligible']})
        response.choices.clear()
        answers.clear()
        self.assertEqual(len(response.answers), 3)
        self.assertEqual(json.loads(response.to_json()), response.to_dict())

    # Presentation rounds only emitted text; machine output retains even small probabilities.
    def test_display_and_machine_serialization_have_explicit_precision_policies(self):
        response = JevResponse(model='fixture', answers={'eligible': NoulAnswer(noul=0.0049)}, usage=Usage())
        self.assertIn('"noul": 0.00', response.json)
        self.assertEqual(json.loads(response.json)['answers']['eligible']['noul'], 0)
        self.assertEqual(json.loads(response.to_json(indent=2))['answers']['eligible']['noul'], 0.0049)
        self.assertEqual(response.nouls['eligible'].noul, 0.0049)

    # Recursive display layout must also handle rubric arrays and empty nested containers.
    def test_display_formats_nested_rubrics_as_valid_json(self):
        answer = ScoreAnswer(score=0, confidence=0, legend={0: ['degraded \u2713', {}, [], {'ratio': 0.125}]}, probabilities={0: 1})
        response = JevResponse(model='fixture', answers={'priority': answer}, usage=Usage())
        displayed = json.loads(response.json)
        self.assertEqual(displayed['answers']['priority']['legend']['0'], ['degraded \u2713', {}, [], {'ratio': 0.12}])
        self.assertEqual(answer.legend[0][-1]['ratio'], 0.125)

    # Missing telemetry is distinct from observed zero and accepts no coercion from booleans.
    def test_usage_preserves_unknown_counts_and_rejects_invalid_counter_types(self):
        for count in (None, 0, 91):
            self.assertEqual(Usage(input_tokens=count).to_dict(), {'input_tokens': count, 'output_tokens': None})
        for field in ('input_tokens', 'output_tokens'):
            for invalid in (-1, True, 1.5, '7'):
                with self.subTest(field=field, invalid=invalid), self.assertRaises(ValueError):
                    Usage(**{field: invalid})

    # Transport cannot publish an empty envelope or substitute wire dictionaries for domain answers.
    def test_response_envelope_rejects_invalid_identity_members_and_usage(self):
        valid = dict(model='fixture', answers={'q': NoulAnswer(noul=0.5)}, usage=Usage())
        for field, value in (
            ('model', ' '), ('answers', {}), ('answers', {'': NoulAnswer(noul=0.5)}),
            ('answers', {'q': {'type': 'noul', 'noul': 0.5}}), ('usage', {}),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                JevResponse(**dict(valid, **{field: value}))
