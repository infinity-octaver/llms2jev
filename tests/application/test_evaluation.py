"""Application orchestration checked through recording protocol mocks.

A fixed evidence vector isolates binding, encoding, projection, and usage from
model behavior. Extension and error tests observe the actual public service
boundary instead of maintaining a second custom execution implementation.
"""
import unittest
from unittest.mock import Mock

from llms2jev import BinaryScores, Choice, JevRequest, LLM2Jev, Noul, Score, Usage


class EvaluationOrchestrationContracts(unittest.TestCase):
    # Mixed candidate groups must consume one aligned vector and return independently typed answers.
    def test_single_evaluation_preserves_candidate_alignment_and_measured_usage(self):
        runtime = Mock()
        usage = Usage(input_tokens=73, output_tokens=0)
        runtime.score.return_value = BinaryScores(yes_probabilities=[0.3, 0.7, 0.6, 0.4, 0.875, 0.25, 0.75], usage=usage)
        # Protocol mocks expose only score; optional metadata must not become arbitrary mock objects.
        del runtime.labels
        request = JevRequest(state='Record awaiting review', model='fixture', questions={
            'queue': Choice(criteria={'automatic': None, 'manual': None}),
            'priority': Score(criteria=['defer', 'inspect']),
            'eligible': Noul(),
            'approved': Noul(criteria={'true': 'approved', 'false': 'denied'}),
        })
        response = LLM2Jev(runtime=runtime).evaluate(request)
        self.assertEqual(response.choices['queue'].choice, 'manual')
        self.assertAlmostEqual(response.scores['priority'].score, 0.4)
        self.assertEqual(response.nouls['eligible'].noul, 0.875)
        self.assertEqual(response.nouls['approved'].noul, 0.25)
        self.assertIs(response.usage, usage)
        runtime.score.assert_called_once()
        arguments = runtime.score.call_args.kwargs
        self.assertEqual(arguments['model'], 'fixture')
        self.assertEqual(len(arguments['prompts']), 7)
        self.assertIn('<candidate>\nautomatic\n</candidate>', arguments['prompts'][0][1]['content'])
        self.assertIn('<candidate>\nfalse\n</candidate>', arguments['prompts'][-1][1]['content'])

    # Extensions control encoding and conditioning through their contracts, not by replacing execution.
    def test_extensions_observe_each_probe_and_override_only_their_own_policy(self):
        runtime = Mock(spec=['score'])
        runtime.score.return_value = BinaryScores(yes_probabilities=[0.1, 0.9])
        encoder = Mock(spec=['encode'])
        prompt = ({'role': 'user', 'content': 'workload-specific'},)
        encoder.encode.return_value = prompt
        distribution = Mock(return_value=(0.75, 0.25))
        evaluator = LLM2Jev(runtime=runtime, encoder=encoder, distribution=distribution).bind(
            model='fixture', questions={'queue': Choice(criteria={'manual': None, 'automatic': None})},
        )
        result = evaluator.evaluate(state='record')
        self.assertEqual(result.choices['queue'].probabilities, {'manual': 0.75, 'automatic': 0.25})
        self.assertEqual([call.args[0].candidate for call in encoder.encode.call_args_list], ['manual', 'automatic'])
        self.assertEqual(runtime.score.call_args.kwargs['prompts'], (prompt, prompt))
        distribution.assert_called_once_with((0.1, 0.9))

    # Errors retain their category, and extra evidence cannot be silently discarded during assembly.
    def test_upstream_failure_and_evidence_misalignment_remain_observable(self):
        runtime = Mock(spec=['score'])
        evaluator = LLM2Jev(runtime=runtime).bind(model='fixture', questions={'gate': Noul()})
        runtime.score.side_effect = RuntimeError('injected provider failure')
        with self.assertRaisesRegex(RuntimeError, 'injected provider failure'):
            evaluator.evaluate(state='record')
        runtime.score.side_effect = None
        runtime.score.return_value = BinaryScores(yes_probabilities=[0.3, 0.7])
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            evaluator.evaluate(state='record')

    # Runtime evidence must own its values and reject invalid usage before application projection.
    def test_binary_evidence_detaches_support_and_validates_measurement_metadata(self):
        source = [0.125, 0.875]
        evidence = BinaryScores(yes_probabilities=source)
        source.clear()
        self.assertEqual(evidence.yes_probabilities, (0.125, 0.875))
        self.assertEqual(evidence.usage, Usage())
        for values, usage in (([0.4], {}), ([True], Usage()), ([], Usage())):
            with self.subTest(values=values), self.assertRaises(ValueError):
                BinaryScores(yes_probabilities=values, usage=usage)
