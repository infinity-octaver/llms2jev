"""Standalone service composition contracts with mocked owned runtimes. Lifespan,
authentication, served aliases, error categories, and CLI forwarding are checked
independently of an external Ollama daemon.
"""
import sys
import unittest
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient

from llms2jev import BinaryScores, BinaryLabels, ModelIdentity, Usage
from llms2jev.serving.app import create_app
from llms2jev.serving.cli import main


class ServerTests(unittest.TestCase):
    # Prepare a mocked owned async runtime so lifespan, routing, and cleanup can be inspected
    # without a daemon.
    def setUp(self):
        self.runtime = Mock()
        self.runtime.labels = BinaryLabels()
        self.runtime.identity = ModelIdentity(name="installed-model")
        self.runtime.score = AsyncMock(return_value=BinaryScores(
            yes_probabilities=[0.8], usage=Usage(input_tokens=12, output_tokens=1),
        ))
        self.runtime.__aenter__ = AsyncMock(return_value=self.runtime)
        self.runtime.__aexit__ = AsyncMock(return_value=False)
        self.factory = patch('llms2jev.serving.app.AsyncOllamaRuntime', return_value=self.runtime).start()
        self.addCleanup(patch.stopall)
        self.payload = {
            "model": "public-model", "state": "Package delayed",
            "questions": {"delivery": {"type": "noul"}},
        }

    # The app owns one client lifetime and validates its advertised model identity separately from
    # upstream naming.
    def test_lifespan_owns_client_and_served_alias_is_checked(self):
        app = create_app(model="installed-model", served_model_name="public-model")
        self.factory.assert_not_called()
        with TestClient(app) as client:
            self.runtime.__aenter__.assert_awaited_once()
            response = client.post('/v1/systemone', json=self.payload)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()['usage']['output_tokens'], 1)
            self.assertEqual(client.get('/v1/models').json()['data'][0]['id'], 'public-model')
            self.assertEqual(client.get('/health').json(), {"status": "ok"})
            response = client.post('/v1/systemone', json={**self.payload, "model": "unknown"})
            self.assertEqual(response.status_code, 404)
            self.assertEqual(self.runtime.score.await_count, 1)
        self.runtime.__aexit__.assert_awaited_once()
        self.assertFalse(hasattr(app.state, 'systemone_evaluator'))

    # Unauthorized requests must be rejected before reaching model execution or protected
    # discovery routes.
    def test_bearer_key_protects_routes_before_scoring(self):
        app = create_app(model="installed-model", served_model_name="public-model", api_key="secret")
        with TestClient(app) as client:
            for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic secret"}):
                for path in ('/health', '/v1/models', '/openapi.json'):
                    self.assertEqual(client.get(path, headers=headers).status_code, 401)
                response = client.post('/v1/systemone', json=self.payload, headers=headers)
                self.assertEqual(response.status_code, 401)
            self.runtime.score.assert_not_awaited()
            response = client.post('/v1/systemone', json=self.payload, headers={"Authorization": "Bearer secret"})
            self.assertEqual(response.status_code, 200)

    # A scoring failure keeps its server-error category while normal lifespan cleanup still
    # releases the client.
    def test_runtime_failure_does_not_become_input_error_or_leak_client(self):
        self.runtime.score.side_effect = RuntimeError("missing label logprobs")
        with TestClient(create_app(model="installed-model", served_model_name="public-model"),
                        raise_server_exceptions=False) as client:
            self.assertEqual(client.post('/v1/systemone', json=self.payload).status_code, 500)
        self.runtime.__aexit__.assert_awaited_once()

    # Service construction rejects invalid settings and reports optional dependency requirements
    # explicitly.
    def test_configuration_validation_and_missing_server_dependency(self):
        for kwargs in ({"model": ""}, {"model": "model", "served_model_name": ""},
                       {"model": "model", "api_key": ""},
                       {"model": "model", "timeout": 0},
                       {"model": "model", "keep_alive": " "},
                       {"model": "model", "ollama_host": "file:///tmp/model"},
                       {"model": "model", "yes_label": "no"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                create_app(**kwargs)
        with patch.dict('sys.modules', {'fastapi': None}):
            with self.assertRaisesRegex(ImportError, r'llms2jev\[server\]'):
                create_app(model="model")

    # Process arguments and environment credentials must reach app composition without changing
    # their intended precedence.
    def test_cli_passes_explicit_settings_and_environment_key(self):
        app = object()
        runner = Mock()
        with patch('llms2jev.serving.cli.create_app', return_value=app) as factory, \
                patch.dict(sys.modules, {'uvicorn': runner}), \
                patch.dict('os.environ', {'LLMS2JEV_API_KEY': 'env-secret'}):
            main(['--model', 'fixture', '--ollama-host', 'http://remote:11434',
                  '--served-model-name', 'public', '--host', '127.0.0.2', '--port', '9000',
                  '--timeout', '30'])
        factory.assert_called_once_with(
            model='fixture', ollama_host='http://remote:11434', served_model_name='public',
            api_key='env-secret', timeout=30.0, keep_alive='5m',
            yes_label='yes', no_label='no',
        )
        runner.run.assert_called_once_with(app, host='127.0.0.2', port=9000)

    # A negative keep-alive keeps the model loaded and must reach both app composition and the
    # owned runtime.
    def test_keep_alive_reaches_runtime(self):
        app = object()
        with patch('llms2jev.serving.cli.create_app', return_value=app) as factory, \
                patch.dict(sys.modules, {'uvicorn': Mock()}):
            main(['--model', 'fixture', '--keep-alive=-1m'])
        self.assertEqual(factory.call_args.kwargs['keep_alive'], '-1m')
        with TestClient(create_app(model="installed-model", keep_alive="-1m")):
            self.assertEqual(self.factory.call_args.kwargs['keep_alive'], '-1m')
