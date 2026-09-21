"""Sensitive inputs remain usable without entering diagnostic representations."""

import unittest

from llm2jev import (
    AsyncLLM2Jev, BinaryScores, Choice, JevRequest, LLM2Jev, Noul, Score,
    compile_binary_questions,
)


class PrivacyTests(unittest.TestCase):
    def test_request_rules_and_execution_objects_hide_content_in_repr(self):
        secret = 'private-rule-and-context-sentinel'

        class Runtime:
            def __repr__(self):
                return secret

            def score(self, *, model, prompts):
                return BinaryScores(yes_probabilities=[0.75] * len(prompts))

        request = JevRequest(
            state=secret, model='fixture', questions={
                'choice': Choice(instructions=secret, criteria={secret: secret, 'b': None}),
                'score': Score(instructions=secret, criteria=[secret, 'high']),
                'noul': Noul(instructions=secret, criteria={'true': secret}),
            },
        )
        engine = LLM2Jev(runtime=Runtime())
        bound = engine.bind(model=request.model, questions=request.questions)
        prepared = bound._pipeline.prepare(plan=bound._plan, model=bound.model, state=secret)
        objects = [request, *request.questions.values(), *compile_binary_questions(request),
                   engine, bound, bound._plan, bound._pipeline, prepared,
                   *bound._plan.groups, *bound._plan.candidates,
                   AsyncLLM2Jev(runtime=Runtime()).bind(model=request.model, questions=request.questions)]
        for value in objects:
            with self.subTest(type=type(value).__name__):
                self.assertNotIn(secret, repr(value))
        # Explicit serialization and rendering retain the intended data contract.
        self.assertEqual(request.to_dict()['state'], secret)
        self.assertIn(secret, prepared.prompts[0][-1]['content'])
        self.assertEqual(bound.evaluate(state=secret).scores['score'].legend[0], secret)
