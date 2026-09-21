"""Resource ownership state machine shared by independent scoring providers. Transition
rules are centralized while locks remain specific to threads or one event loop. Scoring
and release are mutually exclusive; a failed release blocks new work but permits a
retry. Borrowing evaluators never drive these transitions.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
from enum import Enum
from threading import RLock
from typing import AsyncIterator, Awaitable, Callable, Iterator, Optional


class RuntimeState(Enum):
    READY = "ready"
    CLOSING = "closing"
    CLOSED = "closed"
    CLOSE_FAILED = "close_failed"


class _LifecycleState:
    """Resource transitions; callers provide their own synchronization."""

    # Initialize transition state separately from thread or event-loop synchronization policy.
    def __init__(self) -> None:
        self.state = RuntimeState.READY
        self.active_operations = 0

    # Admit work only while ready and release its lease even when scoring raises or is cancelled.
    @contextmanager
    def operation(self) -> Iterator[None]:
        if self.state is not RuntimeState.READY:
            raise RuntimeError(f"runtime is {self.state.value}")
        self.active_operations += 1
        try:
            yield
        finally:
            self.active_operations -= 1

    # Mark release as in progress before invoking provider cleanup; failed cleanup permits retry
    # but blocks scoring.
    @contextmanager
    def closing(self) -> Iterator[bool]:
        if self.state is RuntimeState.CLOSED:
            yield False
            return
        if self.state is RuntimeState.CLOSING:
            raise RuntimeError("runtime is closing")
        if self.active_operations:
            raise RuntimeError("cannot close a runtime from an active scoring operation")
        self.state = RuntimeState.CLOSING
        try:
            yield True
        except BaseException:
            self.state = RuntimeState.CLOSE_FAILED
            raise
        else:
            self.state = RuntimeState.CLOSED


class RuntimeLifecycle:
    """Serialize inference and shutdown for an owned synchronous engine."""

    # Use a reentrant lock so a provider can inspect its own state without deadlocking synchronous
    # execution.
    def __init__(self) -> None:
        self._lock = RLock()
        self._lifecycle = _LifecycleState()

    # Read state under the same lock that protects scoring and release transitions.
    @property
    def state(self) -> RuntimeState:
        with self._lock:
            return self._lifecycle.state

    # Hold the resource lock for the whole scoring operation, not merely for admission.
    @contextmanager
    def operation(self) -> Iterator[None]:
        with self._lock, self._lifecycle.operation():
            yield

    # Wait for other-thread scoring to finish and invoke cleanup at most once after a successful
    # release.
    def close(self, release: Callable[[], None]) -> None:
        with self._lock, self._lifecycle.closing() as must_release:
            if must_release:
                release()


class AsyncRuntimeLifecycle:
    """Serialize access on the event loop that first uses this resource."""

    # Defer loop-bound lock creation so constructing a runtime before asyncio.run remains valid on
    # Python 3.8.
    def __init__(self) -> None:
        self._lock: Optional[asyncio.Lock] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._lifecycle = _LifecycleState()
        self._owner: Optional[asyncio.Task] = None

    # Expose a nonblocking snapshot; transition mutations occur only within the owning loop's
    # locked operation.
    @property
    def state(self) -> RuntimeState:
        return self._lifecycle.state

    # Bind on first use and reject loop migration deterministically instead of failing only under
    # contention.
    def _operation_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._loop is None:
            # Python 3.8 binds asyncio primitives at construction time.
            self._lock = asyncio.Lock()
            self._loop = loop
        elif self._loop is not loop:
            raise RuntimeError("runtime belongs to a different event loop")
        assert self._lock is not None
        return self._lock

    # Reject same-task reentry before waiting, then release task ownership and the lease on every
    # exit path.
    @asynccontextmanager
    async def operation(self) -> AsyncIterator[None]:
        if self._owner is asyncio.current_task():
            raise RuntimeError("cannot reenter an active scoring operation")
        async with self._operation_lock():
            with self._lifecycle.operation():
                self._owner = asyncio.current_task()
                try:
                    yield
                finally:
                    self._owner = None

    # Queued cancellation leaves the active owner untouched; cleanup failure moves state into the
    # retryable branch.
    async def close(self, release: Callable[[], Awaitable[None]]) -> None:
        if self._owner is asyncio.current_task():
            raise RuntimeError("cannot close a runtime from an active scoring operation")
        async with self._operation_lock():
            with self._lifecycle.closing() as must_release:
                if must_release:
                    self._owner = asyncio.current_task()
                    try:
                        await release()
                    finally:
                        self._owner = None
