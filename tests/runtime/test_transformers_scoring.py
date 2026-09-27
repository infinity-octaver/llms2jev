"""Tensor-path regression with deterministic logits and controlled tokenizer output. Tests
observe mask endpoints, configuration, local-only loading, empty input rejection, and
resource release without model files.
"""

import importlib.util
import math
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from llms2jev import TransformersRuntime


@unittest.skipUnless(importlib.util.find_spec("torch"), "install the transformers extra for CPU tensor tests")
class TransformersScoringTests(unittest.TestCase):
    # Install deterministic tensor and tokenizer doubles, with cleanup restoring provider imports
    # after each scenario.
    def setUp(self):
        import torch
        self.torch = torch
        self.tokenizer = Mock()
        self.tokenizer.pad_token_id = 0
        self.tokenizer.encode.side_effect = lambda label, **kwargs: [2 if label == "yes" else 1]
        self.tokenizer.apply_chat_template.side_effect = lambda messages, **kwargs: messages[-1]["content"]
        self.model = Mock()
        self.auto_model = Mock()
        self.auto_model.from_pretrained.return_value = self.model
        self.auto_tokenizer = Mock()
        self.auto_tokenizer.from_pretrained.return_value = self.tokenizer
        self.modules = patch.dict(sys.modules, {"transformers": SimpleNamespace(
            AutoModelForCausalLM=self.auto_model, AutoTokenizer=self.auto_tokenizer,
        )})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.prompts = tuple(({"role": "user", "content": str(index)},) for index in range(3))

    # Deterministic tensors expose accidental scoring of padded positions and verify exact label
    # conditioning.
    def test_variable_length_batches_use_final_nonpadding_logits(self):
        torch = self.torch
        # One left-padded row and one right-padded row in the same batch.
        self.tokenizer.side_effect = [
            {"input_ids": torch.tensor([[0, 3, 4], [3, 4, 0]]),
             "attention_mask": torch.tensor([[0, 1, 1], [1, 1, 0]])},
            {"input_ids": torch.tensor([[3, 4]]), "attention_mask": torch.tensor([[1, 1]])},
        ]
        first_logits = torch.zeros(2, 3, 4)
        first_logits[:, :, 2] = -20  # A wrong position produces an obviously wrong probability.
        first_logits[0, 2, 2] = math.log(3)   # P(yes) = 0.75
        first_logits[1, 1, 2] = -math.log(3)  # P(yes) = 0.25
        second_logits = torch.zeros(1, 2, 4)  # P(yes) = 0.5
        self.model.side_effect = [SimpleNamespace(logits=first_logits), SimpleNamespace(logits=second_logits)]
        with TransformersRuntime("local-model", device="cpu", batch_size=2) as runtime:
            output = runtime.score(model="request-label", prompts=self.prompts)
        for actual, expected in zip(output.yes_probabilities, (0.75, 0.25, 0.5)):
            self.assertAlmostEqual(actual, expected, places=6)
        self.assertEqual(output.usage.input_tokens, 6)
        self.assertEqual(output.usage.output_tokens, 0)
        self.assertEqual(self.model.call_count, 2)
        self.assertTrue(all(call.kwargs["use_cache"] is False for call in self.model.call_args_list))
        self.assertEqual([call.args[0] for call in self.tokenizer.call_args_list], [["0", "1"], ["2"]])
        self.auto_model.from_pretrained.assert_called_once_with(
            "local-model", local_files_only=True, torch_dtype="auto",
        )
        runtime.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            runtime.score(model="request-label", prompts=self.prompts)

    # Provider construction must honor explicit dtype and device choices while keeping model
    # loading local-only.
    def test_dtype_and_local_loading_configuration(self):
        with TransformersRuntime("local-model", device="cpu", dtype="float32"):
            pass
        self.auto_model.from_pretrained.assert_called_once_with(
            "local-model", local_files_only=True, torch_dtype=self.torch.float32,
        )
        self.auto_tokenizer.from_pretrained.assert_called_once_with("local-model", local_files_only=True)
        self.model.to.assert_called_once_with("cpu")
        self.model.eval.assert_called_once()

    # Tokenizer and dtype preconditions fail before allocating weights that cannot execute the
    # requested path.
    def test_rejects_invalid_dtype_and_missing_padding_before_loading_model(self):
        for dtype in ("not_a_dtype", "softmax"):
            with self.subTest(dtype=dtype), self.assertRaises(ValueError):
                TransformersRuntime("local-model", device="cpu", dtype=dtype)
        self.auto_model.from_pretrained.assert_not_called()
        self.tokenizer.pad_token_id = None
        self.tokenizer.eos_token_id = None
        with self.assertRaisesRegex(ValueError, "pad token or an EOS token"):
            TransformersRuntime("local-model", device="cpu")
        self.auto_model.from_pretrained.assert_not_called()

    # Empty scoring work must fail without invoking a tensor forward pass.
    def test_rejects_empty_prompts_before_running_model(self):
        with TransformersRuntime("local-model", device="cpu") as runtime:
            with self.assertRaises(ValueError):
                runtime.score(model="local-model", prompts=[])
        self.model.assert_not_called()
