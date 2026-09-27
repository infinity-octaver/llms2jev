"""Question-definition contracts before any runtime or compiler is involved.

Fixtures model queue routing, ordered review priority, and an optional predicate
pair. Boundary tables exercise accepted and rejected representations together;
ownership tests verify that caller edits cannot rewrite stored rule content.
"""
import unittest

from llms2jev import Choice, Noul, Score


class QuestionDefinitionContracts(unittest.TestCase):
    # Omission and explicit null have different wire meanings; exercise each question family.
    def test_wire_fields_preserve_optional_state_and_candidate_order(self):
        cases = (
            (Choice(criteria={'review': None, 'archive': ['resolved']}),
             {'type': 'choice', 'criteria': {'review': None, 'archive': ['resolved']}}),
            (Score(criteria=('defer', 'review'), instructions=''),
             {'type': 'score', 'criteria': ['defer', 'review'], 'instructions': ''}),
            (Noul(), {'type': 'noul'}),
            (Noul(criteria={}), {'type': 'noul', 'criteria': {}}),
            (Noul(criteria={'false': None}), {'type': 'noul', 'criteria': {'false': None}}),
            (Noul(criteria={'true': 'approved', 'false': 'rejected'}),
             {'type': 'noul', 'criteria': {'true': 'approved', 'false': 'rejected'}}),
        )
        for definition, expected in cases:
            with self.subTest(definition=type(definition).__name__, expected=expected):
                self.assertEqual(definition.to_dict(), expected)

    # Copy ownership is checked in both directions, including nested criterion descriptions.
    def test_instructions_and_criteria_are_isolated_from_source_and_export_edits(self):
        constructors = (
            lambda document: Choice(criteria={'review': document}, instructions=document),
            lambda document: Score(criteria=[document, 'defer'], instructions=document),
            lambda document: Noul(criteria={'true': document}, instructions=document),
        )
        for constructor in constructors:
            original = {'steps': ['inspect']}
            definition = constructor(original)
            expected = definition.to_dict()
            original['steps'].append('overwrite')
            exported = definition.to_dict()
            exported['instructions']['steps'].clear()
            self.assertEqual(definition.to_dict(), expected)

    # Domain construction permits draft Choices; binding owns executable candidate-count checks.
    def test_draft_choices_remain_serializable_without_inventing_candidates(self):
        for criteria in ({}, {'review': None}):
            self.assertEqual(Choice(criteria=criteria).to_dict()['criteria'], criteria)

    # Rubric boundaries are inclusive and sequence order is the arithmetic order.
    def test_rubric_size_and_order_contract_cover_both_endpoints(self):
        for count in (2, 10):
            levels = [{'priority': position} for position in reversed(range(count))]
            self.assertEqual(Score(criteria=levels).to_dict()['criteria'], levels)
        for rubric in ([], ['single'], list(range(11)), {'low': 'high'}, {'low', 'high'}, b'low', 'low'):
            with self.subTest(rubric=repr(rubric)), self.assertRaises(ValueError):
                Score(criteria=rubric)

    # Invalid scalar roots, labels, cycles, and non-finite leaves fail before model execution.
    def test_rule_validation_rejects_invalid_payload_families(self):
        cycle = []
        cycle.append(cycle)
        for content in (object(), 4, True, {'mass': float('nan')}, {'loop': cycle}):
            for factory in (
                lambda: Choice(criteria={'review': content}),
                lambda: Score(criteria=['defer', content]),
                lambda: Noul(instructions=content),
            ):
                with self.subTest(content_type=type(content).__name__), self.assertRaises(ValueError):
                    factory()
        for labels in ({'': None}, {8: None}):
            with self.assertRaises(ValueError):
                Choice(criteria=labels)
        for labels in ({'yes': None}, {'false': 'ok', 'unknown': None}):
            with self.assertRaises(ValueError):
                Noul(criteria=labels)
