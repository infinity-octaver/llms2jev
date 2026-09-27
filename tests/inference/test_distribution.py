"""Metamorphic contracts for relative candidate support.

Conditioning must preserve ratios, be invariant under valid common rescaling,
and remain symmetric when every candidate has zero support. Boundary inputs
are checked separately so normalization cannot hide invalid runtime evidence.
"""
import math
import unittest

from llms2jev import RelativeSupport


class RelativeConditioningContracts(unittest.TestCase):
    # Positive common scaling changes absolute evidence but not the conditioned answer distribution.
    def test_conditioning_preserves_ratios_and_is_scale_invariant(self):
        policy = RelativeSupport()
        expected = (0.125, 0.375, 0.5)
        for scale in (1.0, 0.5, 0.125):
            actual = policy([0.125 * scale, 0.375 * scale, 0.5 * scale])
            self.assertEqual(actual, expected)
            self.assertAlmostEqual(math.fsum(actual), 1.0)

    # Symmetry applies to every cardinality, including the degenerate single-candidate distribution.
    def test_absent_support_is_uniform_across_candidate_counts(self):
        for size in (1, 2, 5, 9):
            conditioned = RelativeSupport()([0.0] * size)
            self.assertEqual(set(conditioned), {1.0 / size})
            self.assertEqual(len(conditioned), size)
            self.assertAlmostEqual(math.fsum(conditioned), 1.0)

    # Invalid scalar evidence and empty support are admission errors, never normalized output.
    def test_normalization_rejects_empty_nonfinite_and_out_of_range_support(self):
        for evidence in ([], [False], [0.25, -0.25], [2.0], [math.nan], [math.inf]):
            with self.subTest(evidence=evidence), self.assertRaises(ValueError):
                RelativeSupport()(evidence)
