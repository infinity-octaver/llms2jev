import asyncio
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import AsyncMock, Mock

from llm2jev.runtime.lifecycle import AsyncRuntimeLifecycle, RuntimeLifecycle, RuntimeState


class RuntimeLifecycleTests(unittest.TestCase):
    def test_successful_close_is_idempotent_and_rejects_new_operations(self):
        lifecycle = RuntimeLifecycle()
        release = Mock()
        with lifecycle.operation():
            self.assertEqual(lifecycle.state, RuntimeState.READY)
        lifecycle.close(release)
        lifecycle.close(release)
        release.assert_called_once()
        self.assertEqual(lifecycle.state, RuntimeState.CLOSED)
        with self.assertRaisesRegex(RuntimeError, "closed"), lifecycle.operation():
            self.fail("closed runtime accepted work")

    def test_failed_close_is_explicit_and_can_be_retried(self):
        lifecycle = RuntimeLifecycle()
        release = Mock(side_effect=[RuntimeError("shutdown failed"), None])
        with self.assertRaisesRegex(RuntimeError, "shutdown failed"):
            lifecycle.close(release)
        self.assertEqual(lifecycle.state, RuntimeState.CLOSE_FAILED)
        with self.assertRaisesRegex(RuntimeError, "close_failed"), lifecycle.operation():
            self.fail("failed runtime accepted work")
        lifecycle.close(release)
        self.assertEqual(lifecycle.state, RuntimeState.CLOSED)
        self.assertEqual(release.call_count, 2)

    def test_close_waits_for_active_operation(self):
        lifecycle = RuntimeLifecycle()
        entered, finish, close_started, released = Event(), Event(), Event(), Event()

        def operation():
            with lifecycle.operation():
                entered.set()
                if not finish.wait(2):
                    raise TimeoutError("test operation did not finish")

        def close():
            close_started.set()
            lifecycle.close(released.set)

        with ThreadPoolExecutor(max_workers=2) as pool:
            scoring = pool.submit(operation)
            self.assertTrue(entered.wait(1))
            closing = pool.submit(close)
            try:
                self.assertTrue(close_started.wait(1))
                self.assertFalse(released.is_set())
            finally:
                finish.set()
            scoring.result(timeout=2)
            closing.result(timeout=2)
        self.assertTrue(released.is_set())
        self.assertEqual(lifecycle.state, RuntimeState.CLOSED)

    def test_reentrant_close_cannot_release_an_active_engine(self):
        lifecycle = RuntimeLifecycle()
        release = Mock()
        with lifecycle.operation():
            with self.assertRaisesRegex(RuntimeError, "active scoring"):
                lifecycle.close(release)
        self.assertEqual(lifecycle.state, RuntimeState.READY)
        release.assert_not_called()


class AsyncRuntimeLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_close_waits_for_scoring_and_closes_once(self):
        lifecycle = AsyncRuntimeLifecycle()
        entered, finish = asyncio.Event(), asyncio.Event()
        release = AsyncMock()

        async def operation():
            async with lifecycle.operation():
                entered.set()
                await finish.wait()

        scoring = asyncio.create_task(operation())
        await asyncio.wait_for(entered.wait(), 1)
        closing = asyncio.create_task(lifecycle.close(release))
        await asyncio.sleep(0)
        release.assert_not_awaited()
        finish.set()
        await asyncio.wait_for(asyncio.gather(scoring, closing), 1)
        await lifecycle.close(release)
        release.assert_awaited_once()
        self.assertEqual(lifecycle.state, RuntimeState.CLOSED)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            async with lifecycle.operation():
                self.fail("closed runtime accepted work")

    async def test_cancelled_or_failed_close_is_retryable_but_cannot_score(self):
        for error in (RuntimeError("close failed"), asyncio.CancelledError()):
            lifecycle = AsyncRuntimeLifecycle()
            release = AsyncMock(side_effect=[error, None])
            with self.assertRaises(type(error)):
                await lifecycle.close(release)
            self.assertEqual(lifecycle.state, RuntimeState.CLOSE_FAILED)
            with self.assertRaisesRegex(RuntimeError, "close_failed"):
                async with lifecycle.operation():
                    self.fail("failed runtime accepted work")
            await lifecycle.close(release)
            self.assertEqual(lifecycle.state, RuntimeState.CLOSED)

    async def test_reentrant_shutdown_and_scoring_fail_without_deadlock(self):
        lifecycle = AsyncRuntimeLifecycle()
        release = AsyncMock()
        async with lifecycle.operation():
            with self.assertRaisesRegex(RuntimeError, "active scoring"):
                await lifecycle.close(release)
            with self.assertRaisesRegex(RuntimeError, "reenter"):
                async with lifecycle.operation():
                    self.fail("reentered operation")
        release.assert_not_awaited()
        self.assertEqual(lifecycle.state, RuntimeState.READY)
