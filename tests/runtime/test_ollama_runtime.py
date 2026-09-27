"""Ollama adapter contracts using in-process HTTP transport. Crafted logprob responses test
exact-label conditioning, usage accounting, privacy, missing capabilities, cancellation,
and owned-client shutdown.
"""
import asyncio
import json
import math
import unittest
from unittest.mock import patch

import httpx

from llms2jev import (
    AsyncLLM2Jev, AsyncOllamaRuntime, Choice, JevRequest, LLM2Jev,
    Noul, OllamaRuntime, OllamaScoringError, Usage,
)


PROMPT = ({"role": "user", "content": "Delivery issue?"},)


# Build a protocol-shaped provider response with explicit token evidence and usage counters for
# adapter tests.
def completion(yes=0.8, no=0.2, *, labels=("yes", "no")):
    return {
        "done": True, "message": {"role": "assistant", "content": "ignored"},
        "prompt_eval_count": 12, "eval_count": 1,
        "logprobs": [{
            "token": labels[0], "logprob": math.log(yes),
            "top_logprobs": [
                {"token": labels[0], "logprob": math.log(yes)},
                {"token": labels[1], "logprob": math.log(no)},
            ],
        }],
    }


class OllamaRuntimeTests(unittest.TestCase):
    # Construct an owned adapter against an in-process transport and register cleanup with the
    # test lifetime.
    def runtime(self, handler, **kwargs):
        client = httpx.Client(base_url="http://ollama/", transport=httpx.MockTransport(handler))
        with patch('httpx.Client', return_value=client):
            runtime = OllamaRuntime("fixture", **kwargs)
        self.addCleanup(runtime.close)
        return runtime, client

    # Wire requests must use the configured model, exact labels, candidate order, and actual token
    # counters.
    def test_binary_logprobs_request_order_fixed_model_and_usage(self):
        requests = []

        # Serve controlled provider evidence through the mock HTTP transport so request policy and
        # timing remain observable.
        def handler(request):
            requests.append(json.loads(request.content))
            self.assertEqual(request.url.path, '/api/chat')
            return httpx.Response(200, json=completion(0.08 if len(requests) == 1 else 0.03, 0.02))

        runtime, client = self.runtime(handler)
        output = runtime.score(model="display-alias", prompts=[PROMPT, PROMPT])
        self.assertAlmostEqual(output.yes_probabilities[0], 0.8)
        self.assertAlmostEqual(output.yes_probabilities[1], 0.6)
        self.assertEqual(output.usage, Usage(input_tokens=24, output_tokens=2))
        self.assertEqual(requests[0], {
            "model": "fixture", "messages": list(PROMPT), "stream": False,
            "think": False, "logprobs": True, "top_logprobs": 20, "keep_alive": "5m",
            "options": {"num_predict": 1, "temperature": 0, "repeat_penalty": 1},
        })
        runtime.close()
        runtime.close()
        self.assertTrue(client.is_closed)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            runtime.score(model="fixture", prompts=[PROMPT])
        with self.assertRaisesRegex(RuntimeError, "closed"):
            runtime.__enter__()

    # Custom label pairs must remain aligned and extreme logprobs must normalize without
    # underflow.
    def test_custom_labels_follow_encoder_and_condition_logprobs_without_underflow(self):
        payload = completion(labels=("Y", "N"))
        payload["logprobs"][0]["logprob"] = -1000.0
        payload["logprobs"][0]["top_logprobs"] = [
            {"token": "Y", "logprob": -1000.0}, {"token": "N", "logprob": -1001.0},
        ]

        # Serve controlled provider evidence through the mock HTTP transport so request policy and
        # timing remain observable.
        def handler(request):
            self.assertIn("Y, N", json.loads(request.content)["messages"][0]["content"])
            return httpx.Response(200, json=payload)

        runtime, _ = self.runtime(handler, yes_label="Y", no_label="N")
        result = LLM2Jev(runtime=runtime).bind(model="fixture", questions={"q": Noul()}).evaluate(state="text")
        self.assertAlmostEqual(result.nouls["q"].noul, 1 / (1 + math.exp(-1)))

    # Selected-token evidence may complete a label pair, but missing telemetry must not become
    # fabricated zeroes.
    def test_selected_token_can_supply_one_label_and_unknown_usage_stays_unknown(self):
        payload = completion()
        del payload['prompt_eval_count']
        del payload['eval_count']
        payload['logprobs'][0]['top_logprobs'] = payload['logprobs'][0]['top_logprobs'][1:]
        runtime, _ = self.runtime(lambda request: httpx.Response(200, json=payload))
        result = runtime.score(model="fixture", prompts=[PROMPT])
        self.assertAlmostEqual(result.yes_probabilities[0], 0.8)
        self.assertEqual(result.usage, Usage())

    # Incomplete or contradictory provider evidence must fail instead of producing a guessed
    # answer.
    def test_malformed_or_unavailable_scores_never_become_probabilities(self):
        invalid = [None, [], {}, {**completion(), "done": False},
                   {**completion(), "error": "unsupported"},
                   {**completion(), "message": {"thinking": "reasoning"}},
                   {**completion(), "logprobs": []},
                   {**completion(), "logprobs": [None]},
                   {**completion(), "logprobs": [{"top_logprobs": None}]},
                   {**completion(), "logprobs": completion()['logprobs'] * 2}]
        for field, value in (("eval_count", 0), ("eval_count", 2), ("eval_count", True),
                             ("prompt_eval_count", -1), ("prompt_eval_count", "12")):
            invalid.append({**completion(), field: value})
        for value in (float('nan'), float('inf'), -float('inf'), 0.1, True, "-1", None):
            payload = completion()
            payload['logprobs'][0]['top_logprobs'][1]['logprob'] = value
            invalid.append(payload)
        for rows in ([], [None], [{"token": 7, "logprob": -1}],
                     [{"token": "no", "logprob": -1}] * 2,
                     [{"token": "yes", "logprob": -20}],
                     [{"token": "No", "logprob": -1}],
                     [{"token": " no", "logprob": -1}]):
            payload = completion()
            payload['logprobs'][0]['top_logprobs'] = rows
            invalid.append(payload)
        for payload in invalid:
            with self.subTest(payload=payload):
                # Raw JSON permits invalid NaN/Infinity to exercise response validation.
                runtime, _ = self.runtime(lambda request: httpx.Response(200, content=json.dumps(payload)))
                with self.assertRaises(OllamaScoringError):
                    runtime.score(model="fixture", prompts=[PROMPT])

    # A malformed empty scoring request must not allocate an upstream completion call.
    def test_empty_prompts_fail_before_http(self):
        calls = []
        runtime, _ = self.runtime(lambda request: calls.append(request))
        with self.assertRaisesRegex(ValueError, "empty"):
            runtime.score(model="fixture", prompts=[])
        self.assertEqual(calls, [])

    # Provider error text may contain prompt data and must remain outside surfaced scoring
    # diagnostics.
    def test_upstream_error_body_is_not_copied_into_exception(self):
        secret = 'private-upstream-prompt-sentinel'
        runtime, _ = self.runtime(lambda request: httpx.Response(200, json={
            'done': True, 'error': secret,
        }))
        with self.assertRaises(OllamaScoringError) as caught:
            runtime.score(model='fixture', prompts=[PROMPT])
        self.assertNotIn(secret, str(caught.exception))

    # Transport failures must stay observable and cannot trigger hidden duplicated inference
    # calls.
    def test_network_and_http_failures_propagate_without_retry(self):
        for status in (400, 404, 500):
            calls = []

            # Serve controlled provider evidence through the mock HTTP transport so request policy
            # and timing remain observable.
            def handler(request):
                calls.append(request)
                return httpx.Response(status, json={"error": "upstream unavailable"})

            runtime, _ = self.runtime(handler)
            with self.assertRaises(httpx.HTTPStatusError):
                runtime.score(model="fixture", prompts=[PROMPT, PROMPT])
            self.assertEqual(len(calls), 1)

        # Raise a deterministic transport timeout so retry and error-propagation behavior can be
        # asserted.
        def timeout(request):
            raise httpx.ReadTimeout("upstream timed out", request=request)

        runtime, _ = self.runtime(timeout)
        with self.assertRaises(httpx.ReadTimeout):
            runtime.score(model="fixture", prompts=[PROMPT])

    # Bad endpoint or retention configuration should fail before any client resource is allocated.
    def test_configuration_is_validated_before_client_creation(self):
        for kwargs in ({"host": "file:///tmp/x"}, {"host": None}, {"host": "http://"},
                       {"host": "http://localhost?x=1"}, {"timeout": 0}, {"timeout": True},
                       {"timeout": float('inf')}, {"keep_alive": ""},
                       {"yes_label": "no"}, {"yes_label": ""}):
            with self.subTest(kwargs=kwargs), patch('httpx.Client') as client:
                with self.assertRaises(ValueError):
                    OllamaRuntime("fixture", **kwargs)
                client.assert_not_called()

    # Minimal installations need an actionable dependency error only when the provider is
    # constructed.
    def test_missing_optional_dependency_has_install_hint(self):
        with patch.dict('sys.modules', {"httpx": None}):
            with self.assertRaisesRegex(ImportError, r'llms2jev\[ollama\]'):
                OllamaRuntime("fixture")
            with self.assertRaisesRegex(ImportError, r'llms2jev\[ollama\]'):
                AsyncOllamaRuntime("fixture")


class AsyncOllamaRuntimeTests(unittest.IsolatedAsyncioTestCase):
    # Construct an owned adapter against an in-process transport and register cleanup with the
    # test lifetime.
    def runtime(self, handler):
        client = httpx.AsyncClient(base_url="http://ollama/", transport=httpx.MockTransport(handler))
        with patch('httpx.AsyncClient', return_value=client):
            runtime = AsyncOllamaRuntime("fixture")
        self.addAsyncCleanup(runtime.aclose)
        return runtime, client

    # The async HTTP adapter must assemble the same categorical answer as its synchronous
    # counterpart.
    async def test_end_to_end_choice_matches_sync_and_preserves_order(self):
        requests = []

        # Serve controlled provider evidence through the mock HTTP transport so request policy and
        # timing remain observable.
        async def handler(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json=completion(0.8 if len(requests) == 1 else 0.3, 0.2))

        runtime, client = self.runtime(handler)
        async with runtime:
            response = await AsyncLLM2Jev(runtime=runtime, model_identity=runtime.identity).evaluate(
                JevRequest(state="Package delayed", model="fixture", questions={
                    "route": Choice(criteria={"shipping": "Delivery", "billing": "Payments"}),
                })
            )
        self.assertEqual(response.choices['route'].choice, 'shipping')
        self.assertEqual(response.usage, Usage(input_tokens=24, output_tokens=2))
        self.assertIn("shipping", requests[0]['messages'][-1]['content'])
        self.assertIn("billing", requests[1]['messages'][-1]['content'])
        self.assertTrue(client.is_closed)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            await runtime.score(model="fixture", prompts=[PROMPT])

    # Cancellation ends one lease without closing the owned client or poisoning later scoring.
    async def test_cancelled_scoring_releases_operation_and_keeps_client_usable(self):
        entered = asyncio.Event()
        calls = []

        # Serve controlled provider evidence through the mock HTTP transport so request policy and
        # timing remain observable.
        async def handler(request):
            calls.append(request)
            if len(calls) == 1:
                entered.set()
                await asyncio.Event().wait()
            return httpx.Response(200, json=completion())

        runtime, client = self.runtime(handler)
        task = asyncio.create_task(runtime.score(model="fixture", prompts=[PROMPT]))
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(client.is_closed)
        result = await runtime.score(model="fixture", prompts=[PROMPT])
        self.assertAlmostEqual(result.yes_probabilities[0], 0.8)

    # Native async execution enforces the same evidence completeness and admission rules as
    # synchronous execution.
    async def test_async_rejects_missing_label_and_empty_prompts(self):
        payload = completion()
        payload['logprobs'][0]['top_logprobs'].pop()
        runtime, _ = self.runtime(lambda request: httpx.Response(200, json=payload))
        with self.assertRaisesRegex(OllamaScoringError, "missing"):
            await runtime.score(model="fixture", prompts=[PROMPT])
        with self.assertRaisesRegex(ValueError, "empty"):
            await runtime.score(model="fixture", prompts=[])
