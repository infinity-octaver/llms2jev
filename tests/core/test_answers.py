"""Answer invariants independent of the algorithm that produced the evidence.

Direct construction is a second boundary: distributions must sum to one,
selected labels must maximize support, and a numeric score must match its
ordered rubric. These checks prevent third-party runtimes from publishing
structurally valid but mathematically inconsistent answers.
"""
import math
import unittest

from llms2jev import ChoiceAnswer, NoulAnswer, ScoreAnswer


class AnswerInvariantContracts(unittest.TestCase):
    # Ties are valid maxima; a selection outside or below the distribution is not.
    def test_choice_membership_and_maximum_are_checked_independently(self):
        for selection in ('review', 'defer'):
            answer = ChoiceAnswer(choice=selection, confidence=0, probabilities={'review': 0.5, 'defer': 0.5})
            self.assertEqual(answer.to_dict()['choice'], selection)
        for selection in ('missing', 'defer'):
            with self.assertRaises(ValueError):
                ChoiceAnswer(choice=selection, confidence=0.4, probabilities={'review': 0.7, 'defer': 0.3})

    # Unit mass and numeric range are different constraints and must both hold.
    def test_categorical_answers_reject_invalid_mass_and_invalid_concentration(self):
        for mass in ({}, {'x': 0.2}, {'x': 1.1, 'y': -0.1}, {'x': True}, {'x': math.nan}, {'': 1.0}):
            with self.subTest(mass=mass), self.assertRaises(ValueError):
                ChoiceAnswer(choice='x', confidence=0, probabilities=mass)
        for concentration in (-0.01, 1.01, True, math.inf):
            with self.assertRaises(ValueError):
                ChoiceAnswer(choice='x', confidence=concentration, probabilities={'x': 1})

    # Rubric interpretation must not depend on dictionary insertion order.
    def test_score_joins_integer_levels_and_serializes_them_as_string_keys(self):
        legend = {2: {'action': ['escalate']}, 0: 'defer', 1: 'inspect'}
        probabilities = {1: 0.5, 2: 0.25, 0: 0.25}
        answer = ScoreAnswer(score=1.0, confidence=0.25, legend=legend, probabilities=probabilities)
        legend[2]['action'].clear()
        probabilities[2] = 0.9
        payload = answer.to_dict()
        self.assertEqual(payload['legend']['2'], {'action': ['escalate']})
        self.assertEqual(payload['probabilities'], {'1': 0.5, '2': 0.25, '0': 0.25})
        payload['legend']['2']['action'].clear()
        self.assertEqual(answer.legend[2], {'action': ['escalate']})

    # A well-formed distribution cannot rescue a missing level or an inconsistent expectation.
    def test_score_requires_a_contiguous_rubric_and_its_exact_expectation(self):
        cases = (
            dict(score=0.4, legend={0: 'defer', 1: 'inspect'}, probabilities={0: 0.5, 1: 0.5}),
            dict(score=0, legend={}, probabilities={0: 1}),
            dict(score=1, legend={1: 'inspect'}, probabilities={1: 1}),
            dict(score=0, legend={False: 'defer'}, probabilities={0: 1}),
            dict(score=0, legend={0: 'defer', 1: 'inspect'}, probabilities={0: 1}),
            dict(score=True, legend={0: 'defer'}, probabilities={0: 1}),
            dict(score=math.nan, legend={0: 'defer'}, probabilities={0: 1}),
        )
        for fields in cases:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                ScoreAnswer(confidence=0, **fields)

    # Predicate endpoints are legal probabilities; booleans and non-finite values are not evidence.
    def test_predicate_answer_accepts_endpoints_and_rejects_nonprobabilities(self):
        for probability in (0, 0.375, 1):
            self.assertEqual(NoulAnswer(noul=probability).to_dict(), {'type': 'noul', 'noul': probability})
        for invalid in (True, -0.1, 1.1, math.inf, math.nan, '0.5'):
            with self.assertRaises(ValueError):
                NoulAnswer(noul=invalid)
