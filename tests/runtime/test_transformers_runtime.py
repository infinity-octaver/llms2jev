"""Tokenizer admission and chat-prefix contracts without optional model libraries.

Mock collaborators expose exact calls rather than a parallel tokenizer
implementation. Tests distinguish vocabulary-coordinate validity, template
configuration, and batching errors that must fail before loading any weights.
"""
import unittest
from unittest.mock import Mock

from llms2jev import TransformersRuntime
from llms2jev.runtime.transformers.tokenization import render_generation_prefix, resolve_label_token


class TokenizerAdmissionContracts(unittest.TestCase):
    # Exactly one nonnegative integer token defines a legal next-token scoring coordinate.
    def test_label_resolution_validates_coordinate_shape_and_disables_special_tokens(self):
        tokenizer = Mock()
        tokenizer.encode.return_value = [43]
        self.assertEqual(resolve_label_token(tokenizer, 'accept', 'positive label'), 43)
        tokenizer.encode.assert_called_once_with('accept', add_special_tokens=False)
        for ids in ([], [2, 9], [-1], [True], ['43']):
            tokenizer.encode.return_value = ids
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, 'exactly one token'):
                resolve_label_token(tokenizer, 'accept', 'positive label')

    # Thinking mode is an explicit caller choice, while prefix rendering must never tokenize twice.
    def test_generation_prefix_forwards_thinking_policy_and_preserves_messages(self):
        prompt = ({'role': 'user', 'content': 'Record requires manual review.'},)
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = 'assistant-prefix'
        for thinking in (False, True):
            self.assertEqual(render_generation_prefix(tokenizer, prompt, enable_thinking=thinking), 'assistant-prefix')
            tokenizer.apply_chat_template.assert_called_with(
                list(prompt), tokenize=False, add_generation_prompt=True, enable_thinking=thinking,
            )
        self.assertEqual(prompt[0]['content'], 'Record requires manual review.')

    # Construction must reject malformed batch sizes before importing or loading model dependencies.
    def test_batch_admission_rejects_nonpositive_noninteger_and_boolean_sizes(self):
        for size in (0, -3, True, 2.5, '8'):
            with self.subTest(size=size), self.assertRaises(ValueError):
                TransformersRuntime('path-that-must-not-be-opened', batch_size=size)
