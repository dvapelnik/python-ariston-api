"""Request queue with a minimum pause between two requests."""

from __future__ import annotations

import asyncio
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from typing import AsyncIterator, Iterator


def validate_spacing_seconds(spacing_seconds: float) -> float:
    """Return the spacing as a float, or raise for a value that is not usable."""
    spacing = float(spacing_seconds)
    if spacing != spacing or spacing < 0 or spacing == float("inf"):
        raise ValueError("request spacing must be a finite number of seconds >= 0")
    return spacing


class RequestSpacer:
    """Send requests one at a time, with a minimum pause between them.

    The pause is counted from the end of one request to the start of the next.
    A spacing of 0 turns the queue off: requests are neither delayed nor
    serialized, so they can run in parallel.

    One instance serves the blocking and the asyncio callers of one account.
    Each kind has its own lock; both share the time of the last request.
    """

    def __init__(self, spacing_seconds: float = 0.0) -> None:
        self._spacing_seconds = validate_spacing_seconds(spacing_seconds)
        self._last_finished_at: float | None = None
        self._lock = threading.Lock()
        self._async_lock = asyncio.Lock()

    @property
    def spacing_seconds(self) -> float:
        """Minimum pause between two requests, in seconds. 0 means no queue."""
        return self._spacing_seconds

    @spacing_seconds.setter
    def spacing_seconds(self, spacing_seconds: float) -> None:
        self._spacing_seconds = validate_spacing_seconds(spacing_seconds)

    def _remaining_pause(self) -> float:
        """Return the seconds to wait before the next request can start."""
        if self._last_finished_at is None:
            return 0.0
        elapsed = time.monotonic() - self._last_finished_at
        return max(0.0, self._spacing_seconds - elapsed)

    def _mark_finished(self) -> None:
        self._last_finished_at = time.monotonic()

    @contextmanager
    def slot(self) -> Iterator[None]:
        """Hold the queue for one blocking request."""
        if self._spacing_seconds <= 0:
            yield
            return
        with self._lock:
            pause = self._remaining_pause()
            if pause > 0:
                time.sleep(pause)
            try:
                yield
            finally:
                self._mark_finished()

    @asynccontextmanager
    async def async_slot(self) -> AsyncIterator[None]:
        """Hold the queue for one asyncio request."""
        if self._spacing_seconds <= 0:
            yield
            return
        async with self._async_lock:
            pause = self._remaining_pause()
            if pause > 0:
                await asyncio.sleep(pause)
            try:
                yield
            finally:
                self._mark_finished()
