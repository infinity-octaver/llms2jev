"""Contract checks for the shared outbound HTTP boundary. In-memory transports verify
wire preservation, authentication, validation before network work, response failures,
and resource cleanup without an Ollama daemon or downloaded model.
"""
import asyncio
import unittest

import httpx

from llms2jev.transport.client import ServiceEndpoint, ServiceError


class ClientTests(unittest.IsolatedAsyncioTestCase):
    # Valid envelopes and configured credentials must reach the same fixed service endpoint.
    async def test_evaluation_preserves_json_state_and_bearer_auth(self):
        requests = []
        # Capture the outbound request while supplying a small successful service envelope.
        def handle(request):
            requests.append(request)
            return httpx.Response(200, json={"answers": {}, "usage": {"input_tokens": 4}})
        endpoint = ServiceEndpoint(url="http://service/prefix", api_key="secret")
        payload = {"model": "local", "state": {"text": "private"},
                   "questions": {"flag": {"type": "noul", "instructions": "Relevant?"}}}
        async with endpoint.connect(transport=httpx.MockTransport(handle)) as client:
            response = await client.evaluate(payload)
            self.assertEqual(response['usage']['input_tokens'], 4)
        import json
        self.assertEqual(json.loads(requests[0].content), payload)
        self.assertEqual(str(requests[0].url), 'http://service/prefix/v1/systemone')
        self.assertEqual(requests[0].headers['authorization'], 'Bearer secret')
        self.assertTrue(client._session.is_closed)

    # Invalid rules must fail before the HTTP transport can observe a request.
    async def test_invalid_envelope_does_not_reach_network(self):
        # Any call here is a test failure: validation owns rejection before transmission.
        def unexpected(request):
            self.fail('invalid payload reached network')
        async with ServiceEndpoint().connect(transport=httpx.MockTransport(unexpected)) as client:
            with self.assertRaises(ServiceError) as raised:
                await client.evaluate({"state": "private"})
        self.assertNotIn('private', str(raised.exception))

    # HTTP statuses, redirects, malformed JSON, and unexpected shapes cannot leak response bodies.
    async def test_unsuccessful_responses_are_sanitized(self):
        for status, body in [(401, b'secret'), (404, b'secret'), (422, b'secret'),
                             (500, b'secret'), (302, b'secret'), (200, b'secret'), (200, b'[]')]:
            with self.subTest(status=status, body=body):
                # Return controlled responses including a redirect that must not be followed.
                def handle(request):
                    return httpx.Response(status, content=body, headers={'location': 'http://other'})
                async with ServiceEndpoint().connect(transport=httpx.MockTransport(handle)) as client:
                    with self.assertRaises(ServiceError) as raised:
                        await client.health()
                    self.assertNotIn('secret', str(raised.exception))
                    self.assertNotIn('other', str(raised.exception))

    # Transport errors are content-free; cancellation retains its native control-flow meaning.
    async def test_network_failure_and_cancellation_close_the_session(self):
        for failure in (httpx.ConnectError('private'), httpx.ReadTimeout('private'), asyncio.CancelledError()):
            with self.subTest(failure=type(failure)):
                # Raise at the HTTP boundary to exercise ownership during exceptional exit.
                def handle(request):
                    raise failure
                expected = asyncio.CancelledError if isinstance(failure, asyncio.CancelledError) else ServiceError
                with self.assertRaises(expected):
                    async with ServiceEndpoint().connect(transport=httpx.MockTransport(handle)) as client:
                        await client.models()
                self.assertTrue(client._session.is_closed)

    # Connection errors must omit supplied URL and key content while accepting ordinary base paths.
    def test_connection_configuration(self):
        for settings in ({'url': 'file:///private'}, {'url': 'http://user:secret@host'},
                         {'url': 'http://host?secret=1'}, {'url': 'http://host#private'},
                         {'url': 'http://host:invalid'}, {'timeout': 0}, {'timeout': float('nan')},
                         {'timeout': True}, {'api_key': ''}, {'api_key': 'secret\nheader'}):
            with self.subTest(settings=settings), self.assertRaises(ValueError) as raised:
                ServiceEndpoint(**settings)
            self.assertNotIn('private', str(raised.exception))
            self.assertNotIn('secret', str(raised.exception))
        self.assertNotIn('secret', repr(ServiceEndpoint(api_key='secret')))
