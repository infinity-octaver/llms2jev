import unittest
from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm2jev import AsyncLLM2Jev, BinaryScores, ModelIdentity, Usage
from llm2jev.transport.http import register_systemone_route


class FakeRuntime:
    async def score(self, *, model, prompts):
        return BinaryScores(yes_probabilities=[0.8] * len(prompts), usage=Usage(input_tokens=3, output_tokens=0))


class SystemOneRouteTests(unittest.TestCase):
    def setUp(self):
        self.app = FastAPI()
        self.runtime = FakeRuntime()
        self.runtime.score = AsyncMock(wraps=self.runtime.score)
        self.service = AsyncLLM2Jev(runtime=self.runtime, model_identity=ModelIdentity(name="local-model"))
        register_systemone_route(self.app, evaluator=self.service)
        self.client = TestClient(self.app, raise_server_exceptions=False)
        self.addCleanup(self.client.close)
        self.payload = {"state": "Package delayed", "model": "local-model", "questions": {"delivery": {"type": "noul"}}}

    def test_valid_request_and_openapi_schema(self):
        response = self.client.post('/v1/systemone', json=self.payload)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "model": "local-model", "answers": {"delivery": {"type": "noul", "noul": 0.8}},
            "usage": {"input_tokens": 3, "output_tokens": 0},
        })
        schema = self.client.get('/openapi.json').json()
        self.assertIn("/v1/systemone", schema["paths"])

    def test_empty_and_single_choice_return_422_without_scoring(self):
        for criteria in ({}, {"shipping": "Delivery"}):
            self.payload["questions"] = {"route": {"type": "choice", "criteria": criteria}}
            response = self.client.post('/v1/systemone', json=self.payload)
            self.assertEqual(response.status_code, 422, response.text)
        self.runtime.score.assert_not_awaited()

    def test_mapping_score_returns_422_without_scoring(self):
        self.payload["questions"] = {"urgency": {"type": "score", "criteria": {"low": "Routine", "high": "Urgent"}}}
        self.assertEqual(self.client.post('/v1/systemone', json=self.payload).status_code, 422)
        self.runtime.score.assert_not_awaited()

    def test_unknown_model_returns_404_without_scoring(self):
        self.payload["model"] = "unknown"
        self.assertEqual(self.client.post('/v1/systemone', json=self.payload).status_code, 404)
        self.runtime.score.assert_not_awaited()

    def test_invalid_body_and_nonfinite_content_return_422(self):
        for body in ([], {"state": "missing fields"}, {**self.payload, "state": 1}):
            self.assertEqual(self.client.post('/v1/systemone', json=body).status_code, 422)
        response = self.client.post('/v1/systemone', content='{"state":{"v":NaN},"model":"local-model","questions":{"q":{"type":"noul"}}}', headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 422)
        self.runtime.score.assert_not_awaited()

    def test_runtime_value_error_remains_server_error(self):
        self.runtime.score.side_effect = ValueError("broken model output")
        response = self.client.post('/v1/systemone', json=self.payload)
        self.assertEqual(response.status_code, 500)

    def test_injected_evaluator_requires_checked_model_identity(self):
        with self.assertRaisesRegex(ValueError, "model_identity"):
            register_systemone_route(self.app, evaluator=AsyncLLM2Jev(runtime=FakeRuntime()))

    def test_registration_is_idempotent(self):
        register_systemone_route(self.app, evaluator=self.service)
        routes = [route for route in self.app.routes if route.path == '/v1/systemone']
        self.assertEqual(len(routes), 1)

    def test_framework_validation_never_echoes_input(self):
        secret = 'private-prompt-sentinel'
        for body in ([secret], secret, 42):
            with self.subTest(body_type=type(body).__name__):
                response = self.client.post('/v1/systemone', json=body)
                self.assertEqual(response.status_code, 422)
                self.assertNotIn(secret, response.text)
        response = self.client.post('/v1/systemone', content='{"' + secret + '":',
                                    headers={'Content-Type': 'application/json'})
        self.assertEqual(response.status_code, 422)
        self.assertNotIn(secret, response.text)
        self.runtime.score.assert_not_awaited()

    def test_model_and_runtime_errors_do_not_expose_sensitive_content(self):
        secret = 'private-prompt-sentinel'
        response = self.client.post('/v1/systemone', json={**self.payload, 'model': secret})
        self.assertEqual(response.status_code, 404)
        self.assertNotIn(secret, response.text)
        self.runtime.score.side_effect = RuntimeError(secret)
        # Handled errors must remain private even under ASGI debug mode.
        self.app.debug = True
        with TestClient(self.app) as client, self.assertNoLogs('llm2jev'):
            response = client.post('/v1/systemone', json=self.payload)
        self.assertEqual(response.status_code, 500)
        self.assertNotIn(secret, response.text)

    def test_route_privacy_does_not_replace_host_app_error_handlers(self):
        @self.app.post('/unrelated')
        async def unrelated(payload: dict[str, object]):
            return payload

        response = self.client.post('/unrelated', json=['ordinary validation'])
        self.assertEqual(response.status_code, 422)
        self.assertIsInstance(response.json()['detail'], list)
