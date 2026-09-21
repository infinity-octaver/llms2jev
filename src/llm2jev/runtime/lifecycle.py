from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from enum import Enum
from threading import RLock


class RuntimeState(Enum):
    READY = "ready"
    CLOSING = "closing"
    CLOSED = "closed"
    CLOSE_FAILED = "close_failed"


class RuntimeLifecycle:
    """Serialize inference and shutdown for an owned synchronous engine."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._state = RuntimeState.READY
        self._active_operations = 0

    @property
    def state(self) -> RuntimeState:
        with self._lock:
            return self._state

    @contextmanager
    def operation(self) -> Iterator[None]:
        with self._lock:
            if self._state is not RuntimeState.READY:
                raise RuntimeError(f"runtime is {self._state.value}")
            self._active_operations += 1
            try:
                yield
            finally:
                self._active_operations -= 1

    def close(self, release: Callable[[], None]) -> None:
        with self._lock:
            if self._state is RuntimeState.CLOSED:
                return
            if self._state is RuntimeState.CLOSING:
                raise RuntimeError("runtime is closing")
            if self._active_operations:
                raise RuntimeError("cannot close a runtime from an active scoring operation")
            self._state = RuntimeState.CLOSING
            try:
                release()
            except BaseException:
                self._state = RuntimeState.CLOSE_FAILED
                raise
            self._state = RuntimeState.CLOSED


class AsyncRuntimeLifecycle:
    """Serialize async scoring and client shutdown without blocking the loop."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._state = RuntimeState.READY
        self._owner: asyncio.Task[object] | None = None

    @property
    def state(self) -> RuntimeState:
        return self._state

    @asynccontextmanager
    async def operation(self) -> AsyncIterator[None]:
        if self._owner is asyncio.current_task():
            raise RuntimeError("cannot reenter an active scoring operation")
        async with self._lock:
            if self._state is not RuntimeState.READY:
                raise RuntimeError(f"runtime is {self._state.value}")
            self._owner = asyncio.current_task()
            try:
                yield
            finally:
                self._owner = None

    async def close(self, release: Callable[[], Awaitable[None]]) -> None:
        if self._owner is asyncio.current_task():
            raise RuntimeError("cannot close a runtime from an active scoring operation")
        async with self._lock:
            if self._state is RuntimeState.CLOSED:
                return
            self._state = RuntimeState.CLOSING
            self._owner = asyncio.current_task()
            try:
                await release()
            except BaseException:
                self._state = RuntimeState.CLOSE_FAILED
                raise
            else:
                self._state = RuntimeState.CLOSED
            finally:
                self._owner = None
