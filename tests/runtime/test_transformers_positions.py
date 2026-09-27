"""Real tiny-model regression for batch-position and suffix-projection equivalence. Random
GPT-2 and Qwen2 weights require no downloads; equal inputs must retain their scores
beside longer padded records.
"""
import importlib.util
import inspect
import unittest
from unittest.mock import patch

from llms2jev import TransformersRuntime


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
    "install transformers extra for model position regression",
)
class PositionTests(unittest.TestCase):
    # Real tiny models must preserve a record's score across padding changes and native/full-logit
    # execution.
    def test_absolute_positions_are_independent_of_batch_composition(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel, Qwen2Config, Qwen2ForCausalLM

        class Tokenizer:
            padding_side = "left"
            pad_token_id = 0

            # Record or synthesize only the prompt behavior needed by this test, leaving model
            # execution outside the fixture.
            def encode(self, label, **kwargs):
                return [2 if label == "yes" else 1]

            # Return predictable rendered content while recording template flags, without
            # depending on external tokenizer files.
            def apply_chat_template(self, messages, **kwargs):
                return messages[-1]["content"]

            # Materialize controlled tensor rows and masks so padding and endpoint selection can
            # be tested independently of tokenization.
            def __call__(self, texts, **kwargs):
                rows = [[3, 4] if text == "short" else [3, 4, 5, 6] for text in texts]
                width = max(map(len, rows))
                padded = []
                for row in rows:
                    padding = [0] * (width - len(row))
                    padded.append(row + padding if self.padding_side == "right" else padding + row)
                ids = torch.tensor(padded)
                return {"input_ids": ids, "attention_mask": (ids != 0).long()}

        torch.manual_seed(5)
        model = GPT2LMHeadModel(GPT2Config(
            vocab_size=20, n_positions=16, n_embd=16,
            n_layer=1, n_head=2, pad_token_id=0,
        )).eval()
        models = [model, Qwen2ForCausalLM(Qwen2Config(
            vocab_size=20, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
            max_position_embeddings=16, pad_token_id=0,
        )).eval()]
        for model in models:
            with self.subTest(model=type(model).__name__), patch(
                "transformers.AutoTokenizer.from_pretrained", return_value=Tokenizer(),
            ), patch(
                "transformers.AutoModelForCausalLM.from_pretrained", return_value=model,
            ), TransformersRuntime("tiny-random", device="cpu") as runtime:
                projected_lengths = []
                hook = model.lm_head.register_forward_pre_hook(
                    lambda module, inputs: projected_lengths.append(inputs[0].shape[1]),
                )
                self.addCleanup(hook.remove)
                supports_selection = "logits_to_keep" in inspect.signature(model.forward).parameters
                self.assertEqual(runtime._supports_logit_selection, supports_selection)
                short = ({"role": "user", "content": "short"},)
                long = ({"role": "user", "content": "long"},)
                alone = runtime.score(model="x", prompts=[short]).yes_probabilities[0]
                batched = runtime.score(model="x", prompts=[short, long]).yes_probabilities
                self.assertEqual(projected_lengths, [1, 3] if supports_selection else [2, 4])
                self.assertAlmostEqual(alone, batched[0], places=6)
                runtime._supports_logit_selection = False
                full = runtime.score(model="x", prompts=[short, long]).yes_probabilities
                for selected, unselected in zip(batched, full):
                    self.assertAlmostEqual(selected, unselected, places=6)
