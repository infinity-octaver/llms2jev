"""Projection invariants for candidate partitions, ties, rubrics, and explicit boolean
pairs. Controlled evidence verifies normalization and assembly independently of runtime
behavior or model quality.
"""
import unittest

from llms2jev import BinaryScores, Choice, Noul, NoulAnswer, Score, Usage
from llms2jev.inference.compilation.compiler import RuleCompiler
from llms2jev.inference.projection import DecisionProjector


class DecisionProjectorTests(unittest.TestCase):
    # A mixed candidate plan must reconstruct each answer family and retain measured runtime
    # counters.
    def test_interprets_all_question_types_and_preserves_usage(self):
        plan = RuleCompiler().compile({
            'department': Choice(criteria={'billing': None, 'returns': None, 'shipping': None}),
            'severity': Score(criteria=['Low', 'Medium', 'High']),
            'refund': Noul(),
            'explicit_refund': Noul(criteria={'true': 'Requested', 'false': 'Not requested'}),
        })
        usage = Usage(input_tokens=120, output_tokens=0)
        response = DecisionProjector().project(
            plan=plan, model='fixture', scores=BinaryScores(
                yes_probabilities=[0.6, 0.2, 0.2, 0.0, 0.76, 0.24, 0.91, 0.8, 0.2],
                usage=usage,
            ),
        )
        self.assertEqual(response.choices['department'].choice, 'billing')
        self.assertAlmostEqual(response.choices['department'].confidence, 0.4)
        self.assertAlmostEqual(response.scores['severity'].score, 1.24)
        self.assertAlmostEqual(response.scores['severity'].confidence, 0.64)
        self.assertEqual(response.nouls['refund'], NoulAnswer(noul=0.91))
        self.assertEqual(response.nouls['explicit_refund'], NoulAnswer(noul=0.8))
        self.assertEqual(response.usage, usage)

    # Conditioning operates on independent supports; equal maxima are resolved by the declared
    # candidate order.
    def test_conditions_independent_support_and_resolves_ties_in_rule_order(self):
        plan = RuleCompiler().compile({'tone': Choice(criteria={'calm': None, 'angry': None})})
        for raw, expected in (([0.9, 0.3], {'calm': 0.75, 'angry': 0.25}),
                              ([0.0, 0.0], {'calm': 0.5, 'angry': 0.5})):
            result = DecisionProjector().project(
                plan=plan, model='fixture', scores=BinaryScores(yes_probabilities=raw),
            )
            self.assertEqual(result.choices['tone'].probabilities, expected)
            self.assertEqual(result.choices['tone'].choice, 'calm')
            self.assertEqual(result.usage, Usage())

    # Zero evidence must produce a symmetric answer distribution for both ordinal levels and
    # explicit boolean pairs.
    def test_zero_support_produces_uniform_levels_and_neutral_noul_pair(self):
        plan = RuleCompiler().compile({
            'severity': Score(criteria=['Low', 'Medium', 'High']),
            'check': Noul(criteria={'true': 'Matches'}),
        })
        result = DecisionProjector().project(
            plan=plan, model='fixture', scores=BinaryScores(yes_probabilities=[0] * 5),
        )
        self.assertAlmostEqual(result.scores['severity'].score, 1.0)
        self.assertAlmostEqual(result.scores['severity'].confidence, 0.0)
        self.assertEqual(result.nouls['check'].noul, 0.5)

    # All projected groups use the selected extension rather than silently reverting to a built-in
    # normalization.
    def test_distribution_policy_is_configured_once_for_projection(self):
        plan = RuleCompiler().compile({'tone': Choice(criteria={'calm': None, 'angry': None})})
        projector = DecisionProjector(distribution=lambda _: (0.6, 0.4))
        result = projector.project(
            plan=plan, model='fixture', scores=BinaryScores(yes_probabilities=[0.9, 0.1]),
        )
        self.assertEqual(result.choices['tone'].probabilities, {'calm': 0.6, 'angry': 0.4})

    # Later edits to source definitions cannot change the meaning of already-aligned evidence.
    def test_projects_only_captured_rules_after_original_rubric_changes(self):
        question = Score(criteria=[{'label': ['Low']}, 'High'])
        rules = {'severity': question}
        plan = RuleCompiler().compile(rules)
        question.criteria[0]['label'].append('Changed')
        rules.clear()
        result = DecisionProjector().project(
            plan=plan, model='fixture', scores=BinaryScores(yes_probabilities=[0.3, 0.7]),
        )
        self.assertEqual(result.scores['severity'].legend[0], {'label': ['Low']})

    # Reject missing or excess scores before slicing can silently attach support to the wrong
    # candidate.
    def test_rejects_misaligned_evidence(self):
        plan = RuleCompiler().compile({'check': Noul()})
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            DecisionProjector().project(
                plan=plan, model='fixture', scores=BinaryScores(yes_probabilities=[0.2, 0.8]),
            )
        with self.assertRaisesRegex(TypeError, 'BinaryScores'):
            DecisionProjector().project(plan=plan, model='fixture', scores=[0.8])

    # A policy must be callable and preserve candidate cardinality, finite mass, and unit total.
    def test_rejects_invalid_distribution_policies_and_results(self):
        with self.assertRaises(TypeError):
            DecisionProjector(distribution=None)
        plan = RuleCompiler().compile({'tone': Choice(criteria={'calm': None, 'angry': None})})
        for invalid in ((1.0,), (0.2, 0.2), (float('nan'), 0.5), (-0.1, 1.1)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                DecisionProjector(distribution=lambda _: invalid).project(
                    plan=plan, model='fixture', scores=BinaryScores(yes_probabilities=[0.5, 0.5]),
                )
