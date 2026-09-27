"""JSON traversal contracts: finite leaves, acyclic trees, and snapshot ownership.

A repeated child is legal sharing; a child pointing back to an active ancestor
is a cycle. Tests distinguish these graphs and verify both mutable clones and
recursively immutable evaluation snapshots, including mapping-proxy inputs.
"""
import math
import unittest
from types import MappingProxyType

from llms2jev.utils.json import clone_content, freeze_content, is_content


class JsonOwnershipContracts(unittest.TestCase):
    # A shared subtree is copied per branch instead of being mistaken for a cycle.
    def test_shared_subtrees_are_accepted_and_clones_have_independent_ownership(self):
        child = {'events': ['opened']}
        source = {'first': child, 'second': child}
        self.assertTrue(is_content(source))
        clone = clone_content(source)
        clone['first']['events'].append('closed')
        self.assertEqual(clone['second']['events'], ['opened'])
        self.assertEqual(child['events'], ['opened'])

    # Freezing recursively removes mutation capabilities while a later clone restores wire containers.
    def test_frozen_snapshots_block_mutation_at_every_container_depth(self):
        source = {'records': [{'labels': ['review']}]}
        snapshot = freeze_content(source)
        source['records'].clear()
        with self.assertRaises(TypeError):
            snapshot['extra'] = None
        with self.assertRaises(TypeError):
            snapshot['records'][0]['extra'] = None
        self.assertIsInstance(snapshot['records'], tuple)
        self.assertEqual(clone_content(snapshot), {'records': [{'labels': ['review']}]})

    # Both copy policies reject cycles with an explicit domain error rather than stack exhaustion.
    def test_cycles_are_rejected_in_validation_copy_and_freeze_modes(self):
        array = []
        array.append(array)
        mapping = {}
        mapping['self'] = mapping
        for graph in (array, mapping):
            self.assertFalse(is_content(graph))
            for copy in (clone_content, freeze_content):
                with self.assertRaisesRegex(ValueError, 'cycle'):
                    copy(graph)

    # Scalars may be nested JSON values without becoming valid top-level state documents.
    def test_root_and_leaf_rules_are_separate_and_never_coerce_invalid_data(self):
        for root in ('', [], {}, MappingProxyType({'leaf': None}), [False, 3, 0.5]):
            self.assertTrue(is_content(root))
        for invalid in (None, True, 2, 0.5, b'bytes', {'x': math.nan}, {'x': math.inf}, {1: 'key'}, {'x': object()}):
            self.assertFalse(is_content(invalid))
        for scalar in (None, False, 3, 0.5):
            self.assertEqual(clone_content(scalar), scalar)
