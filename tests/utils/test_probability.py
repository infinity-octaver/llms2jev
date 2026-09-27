"""Evidence and categorical-mass contracts with boundary and metamorphic checks.

Support vectors describe independent yes/no experiments, so their total may
exceed one. Categorical mass must sum to one and is copied without renormalizing.
The expectation check uses fixed arithmetic, independent of answer construction.
"""
import math
import unittest

from llms2jev.utils.probability import categorical_mass, ordinal_expectation, probability_mass, support_values


class ProbabilityContractTests(unittest.TestCase):
    # Validate endpoints and reject Python's implicit bool-as-int numeric coercion.
    def test_scalar_domain_requires_finite_real_probability_mass(self):
        for valid in (0, 0.625, 1):
            self.assertIsInstance(probability_mass(valid), float)
            self.assertEqual(probability_mass(valid), valid)
        for invalid in (True, False, -0.001, 1.001, math.inf, -math.inf, math.nan, '0.2', None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                probability_mass(invalid)

    # Independent candidate supports retain their order and need not have unit total mass.
    def test_support_materialization_does_not_normalize_independent_experiments(self):
        source = [0.75, 0.75, 0.25]
        values = support_values(iter(source))
        source.clear()
        self.assertEqual(values, (0.75, 0.75, 0.25))
        with self.assertRaises(ValueError):
            support_values([])

    # Distribution checking preserves input weights and separates copy ownership from validation.
    def test_categorical_mass_is_detached_and_rejects_nonunit_totals(self):
        source = {'review': 0.625, 'defer': 0.375}
        mass = categorical_mass(source)
        source['review'] = 0
        self.assertEqual(mass, {'review': 0.625, 'defer': 0.375})
        for invalid in ({}, {'review': 0.625}, {'review': 0.625, 'defer': 0.625}):
            with self.assertRaises(ValueError):
                categorical_mass(invalid)

    # Permuting insertion order cannot change the expected value of a fixed ordinal distribution.
    def test_ordinal_expectation_uses_numeric_positions_not_mapping_order(self):
        self.assertEqual(ordinal_expectation({2: 0.5, 0: 0.25, 1: 0.25}), 1.25)
        self.assertEqual(ordinal_expectation({1: 0.25, 2: 0.5, 0: 0.25}), 1.25)
