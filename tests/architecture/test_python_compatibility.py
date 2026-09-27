"""Public introspection and immutable-value contracts across supported Python interpreters.
Successful import is insufficient: evaluated annotations, keyword-only signatures, and
validated dataclass replacement must also work.
"""

import dataclasses
import inspect
import unittest
from typing import get_type_hints

import llms2jev


class PythonCompatibilityTests(unittest.TestCase):
    # Frameworks inspect annotations at runtime; postponed strings alone cannot establish Python
    # 3.8 compatibility.
    def test_public_annotations_can_be_evaluated_at_runtime(self):
        # Importing postponed annotations alone does not prove compatibility.
        # Frameworks and dependency injection tools evaluate those annotations.
        for name in llms2jev.__all__:
            value = getattr(llms2jev, name)
            if not inspect.isclass(value) or not value.__module__.startswith('llms2jev'):
                continue
            with self.subTest(export=name):
                get_type_hints(value)
                for member_name, member in inspect.getmembers(value, inspect.isfunction):
                    if member_name == '__init__' or not member_name.startswith('_'):
                        get_type_hints(member)

    # Explicit Python 3.8 constructors must preserve the caller-facing keyword-only argument
    # contract.
    def test_value_constructors_remain_keyword_only(self):
        for name in llms2jev.__all__:
            value = getattr(llms2jev, name)
            if inspect.isclass(value) and dataclasses.is_dataclass(value):
                with self.subTest(export=name):
                    for parameter in inspect.signature(value).parameters.values():
                        self.assertEqual(parameter.kind, inspect.Parameter.KEYWORD_ONLY)

    # Replacing a frozen value must rerun validation without mutating the original object.
    def test_immutable_values_support_validated_dataclass_replacement(self):
        original = llms2jev.Score(criteria=['routine', 'urgent'])
        replacement = dataclasses.replace(original, instructions='Rate urgency')
        self.assertIsNone(original.instructions)
        self.assertEqual(replacement.criteria, original.criteria)
        self.assertEqual(replacement.instructions, 'Rate urgency')
        with self.assertRaises(dataclasses.FrozenInstanceError):
            replacement.instructions = 'changed'
        with self.assertRaises(ValueError):
            dataclasses.replace(original, criteria=['only one level'])
