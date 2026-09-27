"""Candidate-plan contracts at the boundary between definitions and evaluation.

Tests inspect ordered partitions, explicit versus implicit predicate pairs, and
snapshot ownership. Probe validation is checked separately because a public
probe accepts untrusted input while compilation materializes trusted snapshots.
"""
import unittest

from llms2jev import CandidateProbe, Choice, InvalidRequestError, Noul, Score
from llms2jev.inference.compilation.compiler import RuleCompiler
from llms2jev.utils.json import clone_content


class CandidatePlanContracts(unittest.TestCase):
    # Group boundaries and their flattened order are the contract consumed by both runtime and projector.
    def test_mixed_rule_plan_has_stable_partitions_and_ordinal_positions(self):
        definitions = {
            'gate': Noul(instructions='Needs human review?'),
            'queue': Choice(criteria={'manual': ['uncertain'], 'automatic': None}),
            'priority': Score(criteria=['defer', {'review': True}, ['immediate']]),
        }
        plan = RuleCompiler().compile(definitions)
        self.assertEqual([len(group.candidates) for group in plan.groups], [1, 2, 3])
        self.assertEqual([(entry.question_id, entry.candidate) for entry in plan.candidates], [
            ('gate', 'true'), ('queue', 'manual'), ('queue', 'automatic'),
            ('priority', 0), ('priority', 1), ('priority', 2),
        ])
        self.assertEqual(clone_content(plan.candidates[-2].condition), {'review': True})
        self.assertEqual(plan.candidates[0].objective, 'Needs human review?')
        self.assertEqual([group.question_type for group in plan.groups], ['noul', 'choice', 'score'])

    # Only a nonempty explicit criteria map creates a two-candidate predicate experiment.
    def test_predicate_pair_presence_controls_experiment_count_and_missing_descriptions(self):
        for criteria, candidates, conditions in (
            (None, ['true'], [None]), ({}, ['true'], [None]),
            ({'true': 'approved'}, ['true', 'false'], ['approved', None]),
            ({'false': ['denied']}, ['true', 'false'], [None, ['denied']]),
            ({'false': 'denied', 'true': 'approved'}, ['true', 'false'], ['approved', 'denied']),
        ):
            with self.subTest(criteria=criteria):
                entries = RuleCompiler().compile({'gate': Noul(criteria=criteria)}).candidates
                self.assertEqual([entry.candidate for entry in entries], candidates)
                self.assertEqual(clone_content([entry.condition for entry in entries]), conditions)

    # The compiler snapshots current definitions once and never attaches record context to a reusable plan.
    def test_rule_snapshots_remain_frozen_after_nested_definition_changes(self):
        definition = Choice(criteria={'manual': {'reasons': ['uncertain']}, 'automatic': None})
        plan = RuleCompiler().compile({'queue': definition})
        definition.criteria['manual']['reasons'].clear()
        entry = plan.candidates[0]
        self.assertEqual(clone_content(entry.condition), {'reasons': ['uncertain']})
        self.assertFalse(hasattr(entry, 'context'))
        with self.assertRaises(TypeError):
            entry.condition['reasons'] = []

    # Draft definitions and externally mutated containers are revalidated at binding admission.
    def test_binding_rejects_invalid_collections_and_revalidates_mutated_rules(self):
        altered = Score(criteria=['defer', {'review': True}])
        altered.criteria[1]['invalid'] = object()
        for definitions in ({}, {'q': Choice(criteria={})}, {'q': Choice(criteria={'only': None})},
                            {'': Noul()}, {'q': object()}, {'q': altered}):
            with self.subTest(definitions=repr(definitions)), self.assertRaises(InvalidRequestError):
                RuleCompiler().compile(definitions)


class ProbeAdmissionContracts(unittest.TestCase):
    # Each question family has one candidate representation, independent of its rendering strategy.
    def test_candidate_type_matrix_accepts_only_family_appropriate_identifiers(self):
        for family, accepted, rejected in (
            ('choice', 'manual', ('', 0, True)),
            ('score', 2, ('2', -1, True)),
            ('noul', 'false', ('yes', 1, False)),
        ):
            fields = dict(question_id='q', question_type=family, candidate=accepted,
                          context={'record': 17}, objective=None, condition=None)
            self.assertEqual(CandidateProbe(**fields).candidate, accepted)
            for invalid in rejected:
                with self.subTest(family=family, invalid=invalid), self.assertRaises(ValueError):
                    CandidateProbe(**dict(fields, candidate=invalid))

    # A probe owns public input trees even when its objective and context originally share a child.
    def test_probe_content_is_detached_and_invalid_envelopes_are_rejected(self):
        source = {'record': ['opened']}
        fields = dict(question_id='q', question_type='noul', candidate='true',
                      context=source, objective=source, condition=None)
        probe = CandidateProbe(**fields)
        source['record'].clear()
        self.assertEqual(probe.context, {'record': ['opened']})
        self.assertEqual(probe.objective, {'record': ['opened']})
        for field, invalid in (('question_id', ''), ('question_type', 'unknown'),
                               ('context', 7), ('objective', object()), ('condition', float('nan'))):
            with self.subTest(field=field), self.assertRaises(ValueError):
                CandidateProbe(**dict(fields, **{field: invalid}))
