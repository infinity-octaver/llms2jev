"""MCP protocol checks use the optional SDK with an in-memory HTTP upstream. Tool discovery,
JSON state preservation, and sanitized tool failures are exercised through actual MCP
client calls without a model or external service.
"""
import json
import sys
import unittest

import httpx

from llms2jev.serving.mcp import create_mcp
from llms2jev.transport.client import ServiceEndpoint

try:
    if sys.version_info < (3, 10):
        raise ImportError
    from mcp import Client
except ImportError:
    Client = None


@unittest.skipIf(Client is None, 'MCP SDK 2.x requires the mcp extra and Python 3.10+')
class McpTests(unittest.IsolatedAsyncioTestCase):
    # Discover and invoke tools over the SDK protocol rather than calling decorated functions directly.
    async def test_discovery_and_json_evaluation(self):
        payloads = []
        # Return fixed remote results so transport wrapping can be checked independently of inference.
        def handle(request):
            if request.method == 'POST':
                payloads.append(json.loads(request.content))
                return httpx.Response(200, json={'answers': {'flag': {'type': 'noul', 'noul': 0.8}}})
            return httpx.Response(200, json={'status': 'ok'})
        async with ServiceEndpoint().connect(transport=httpx.MockTransport(handle)) as remote:
            async with Client(create_mcp(remote, model='public-model')) as client:
                tools = await client.list_tools()
                self.assertEqual({tool.name for tool in tools.tools},
                                 {'evaluate_decisions', 'service_health', 'list_models'})
                result = await client.call_tool('evaluate_decisions', {
                    'state': {'text': 'private'}, 'questions': {'flag': {'type': 'noul'}},
                })
                self.assertFalse(result.is_error)
                self.assertEqual(result.structured_content['result']['answers']['flag']['noul'], 0.8)
                result = await client.call_tool('service_health', {})
                self.assertFalse(result.is_error)
        self.assertEqual(payloads[0]['model'], 'public-model')
        self.assertEqual(payloads[0]['state'], {'text': 'private'})

    # HTTP failures should surface as tool errors without upstream body or input content.
    async def test_remote_failure_is_a_sanitized_tool_error(self):
        # Model an upstream failure containing content that must never reach tool consumers.
        def handle(request):
            return httpx.Response(500, text='private upstream prompt')
        async with ServiceEndpoint().connect(transport=httpx.MockTransport(handle)) as remote:
            async with Client(create_mcp(remote, model='local')) as client:
                result = await client.call_tool('service_health', {})
                self.assertTrue(result.is_error)
                text = str(result.content)
                self.assertIn('500', text)
                self.assertNotIn('private', text)

    # Framework argument validation must not echo state or rules before domain parsing begins.
    async def test_invalid_tool_arguments_do_not_echo_inputs(self):
        # Invalid tool calls must be rejected without reaching the upstream service.
        def unexpected(request):
            self.fail('invalid tool arguments reached network')
        async with ServiceEndpoint().connect(transport=httpx.MockTransport(unexpected)) as remote:
            async with Client(create_mcp(remote, model='local')) as client:
                for arguments in ({'state': 'private'}, {'state': 'private', 'questions': 'private'}):
                    result = await client.call_tool('evaluate_decisions', arguments)
                    self.assertTrue(result.is_error)
                    self.assertNotIn('private', str(result.content))
