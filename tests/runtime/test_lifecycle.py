"""Resource-state and synchronization contracts without real provider resources. Events
coordinate races deterministically; tests cover close serialization, retry, reentrancy,
cancellation, and single-loop ownership.
"""
import asyncio
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import AsyncMock, Mock

from llms2jev.runtime.lifecycle import AsyncRuntimeLifecycle, RuntimeLifecycle, RuntimeState


class RuntimeLifecycleTests(unittest.TestCase):
    # Once release succeeds, later closes are harmless and new scoring leases cannot be acquired.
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

    # A failed release blocks scoring but retains enough lifecycle state for an explicit cleanup
    # retry.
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

    # Threaded shutdown must wait for the operation lease instead of freeing a resource mid-score.
    def test_close_waits_for_active_operation(self):
        lifecycle = RuntimeLifecycle()
        entered, finish, close_started, released = Event(), Event(), Event(), Event()

        # Hold the resource lease until the test releases its event, creating a deterministic
        # contention window.
        def operation():
            with lifecycle.operation():
                entered.set()
                if not finish.wait(2):
                    raise TimeoutError("test operation did not finish")

        # Expose the fixture cleanup event so the test can distinguish borrowed evaluation from
        # owned resource shutdown.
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

    # A scorer cannot close its own active engine through a reentrant lock acquisition.
    def test_reentrant_close_cannot_release_an_active_engine(self):
        lifecycle = RuntimeLifecycle()
        release = Mock()
        with lifecycle.operation():
            with self.assertRaisesRegex(RuntimeError, "active scoring"):
                lifecycle.close(release)
        self.assertEqual(lifecycle.state, RuntimeState.READY)
        release.assert_not_called()


class AsyncRuntimeLifecycleTests(unittest.IsolatedAsyncioTestCase):
    # Cancelling queued shutdown must neither invoke cleanup nor revoke another task's resource
    # lease.
    async def test_cancelling_a_waiter_does_not_release_the_active_operation(self):
        lifecycle = AsyncRuntimeLifecycle()
        entered, finish = asyncio.Event(), asyncio.Event()

        # Hold the resource lease until the test releases its event, creating a deterministic
        # contention window.
        async def operation():
            async with lifecycle.operation():
                entered.set()
                await finish.wait()

        scoring = asyncio.create_task(operation())
        await asyncio.wait_for(entered.wait(), 1)
        release = AsyncMock()
        closing = asyncio.create_task(lifecycle.close(release))
        await asyncio.sleep(0)
        closing.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await closing
        release.assert_not_awaited()
        self.assertEqual(lifecycle.state, RuntimeState.READY)
        finish.set()
        await asyncio.wait_for(scoring, 1)
        await lifecycle.close(release)
        release.assert_awaited_once()

    # Async shutdown serializes behind inference and invokes the release coroutine exactly once
    # after success.
    async def test_close_waits_for_scoring_and_closes_once(self):
        lifecycle = AsyncRuntimeLifecycle()
        entered, finish = asyncio.Event(), asyncio.Event()
        release = AsyncMock()

        # Hold the resource lease until the test releases its event, creating a deterministic
        # contention window.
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

    # Cancellation during release is a failed close, not a return to ready state.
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

    # Same-task nested operations must raise before waiting on the task's own async lock.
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


class AsyncLoopOwnershipTests(unittest.TestCase):
    # Python 3.8 lock ownership must bind to the actual execution loop, including the contended
    # path.
    def test_construction_outside_a_loop_supports_contended_first_use(self):
        lifecycle = AsyncRuntimeLifecycle()

        # Create synchronization primitives inside the execution loop and coordinate scoring with
        # queued shutdown.
        async def run():
            entered, finish = asyncio.Event(), asyncio.Event()

            # Signal that a resource lease is active and wait for the test-controlled release
            # event.
            async def scoring():
                async with lifecycle.operation():
                    entered.set()
                    await finish.wait()

            task = asyncio.create_task(scoring())
            await asyncio.wait_for(entered.wait(), 1)
            release = AsyncMock()
            closing = asyncio.create_task(lifecycle.close(release))
            await asyncio.sleep(0)
            release.assert_not_awaited()
            finish.set()
            await asyncio.wait_for(asyncio.gather(task, closing), 1)
            release.assert_awaited_once()

        asyncio.run(run())
        self.assertEqual(lifecycle.state, RuntimeState.CLOSED)

    # Loop ownership is explicit even when an uncontended lock might otherwise appear to work on
    # another loop.
    def test_a_runtime_cannot_move_between_event_loops(self):
        lifecycle = AsyncRuntimeLifecycle()

        # Provide controlled evidence or an explicit suspension/failure point so the enclosing
        # contract test observes execution ordering.
        async def score():
            async with lifecycle.operation():
                pass

        asyncio.run(score())
        with self.assertRaisesRegex(RuntimeError, "different event loop"):
            asyncio.run(score())
        self.assertEqual(lifecycle.state, RuntimeState.READY)
