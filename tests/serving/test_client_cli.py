"""Terminal behavior checks isolate process IO from the service connection. They verify
stdin requests, exit status, safe diagnostics, environment precedence, and JSON output
so scripts can consume successful responses without parsing human-oriented messages.
"""
import io
import json
import unittest
from unittest.mock import AsyncMock, patch

from llms2jev.serving.client_cli import main
from llms2jev.transport.client import ServiceError


class ClientCliTests(unittest.TestCase):
    # Input JSON remains a structured envelope and explicit flags override inherited configuration.
    def test_stdin_evaluation_and_environment_precedence(self):
        payload = {'model': 'local', 'state': 'private', 'questions': {}}
        runner = AsyncMock(return_value={'answers': {}})
        output = io.StringIO()
        with patch('llms2jev.serving.client_cli.execute', runner), \
                patch('sys.stdin', io.StringIO(json.dumps(payload))), patch('sys.stdout', output), \
                patch.dict('os.environ', {'LLMS2JEV_URL': 'http://env', 'LLMS2JEV_API_KEY': 'secret'}):
            main(['evaluate', '--url', 'http://explicit'])
        args, body = runner.call_args.args
        self.assertEqual(args.url, 'http://explicit')
        self.assertEqual(args.api_key, 'secret')
        self.assertEqual(body, payload)
        self.assertEqual(json.loads(output.getvalue()), {'answers': {}})

    # Malformed input must emit no stdout and must not echo the original input on stderr.
    def test_bad_json_exits_without_network_work(self):
        runner = AsyncMock()
        with patch('llms2jev.serving.client_cli.execute', runner), \
                patch('sys.stdin', io.StringIO('private malformed input')), \
                patch('sys.stdout', io.StringIO()) as output, patch('sys.stderr', io.StringIO()) as errors:
            with self.assertRaises(SystemExit) as raised:
                main(['evaluate'])
        self.assertEqual(raised.exception.code, 1)
        self.assertEqual(output.getvalue(), '')
        self.assertNotIn('private', errors.getvalue())
        runner.assert_not_called()

    # Remote service errors remain script-detectable failures rather than successful JSON results.
    def test_remote_error_exits_nonzero(self):
        with patch('llms2jev.serving.client_cli.execute', AsyncMock(side_effect=ServiceError('HTTP 401'))), \
                patch('sys.stderr', io.StringIO()) as errors:
            with self.assertRaises(SystemExit) as raised:
                main(['health'])
        self.assertEqual(raised.exception.code, 1)
        self.assertIn('401', errors.getvalue())
