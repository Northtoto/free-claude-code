"""Shared strict sliding-window rate limiting primitives."""

from __future__ import annotations

import asyncio
import time
from collections import deque


class StrictSlidingWindowLimiter:
    """Strict sliding window limiter.

    Guarantees: at most ``rate_limit`` acquisitions in any interval of length
    ``rate_window`` (seconds).

    Implemented as an async context manager so call sites can do::

        async with limiter:
            ...
    """

    def __init__(self, rate_limit: int, rate_window: float) -> None:
        if rate_limit <= 0:
            raise ValueError("rate_limit must be > 0")
        if rate_window <= 0:
            raise ValueError("rate_window must be > 0")

        self._rate_limit = int(rate_limit)
        self._rate_window = float(rate_window)
        self._times: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        while True:
            wait_time = 0.0
            async with self._lock:
                now = time.monotonic()
                cutoff = now - self._rate_window

                while self._times and self._times[0] <= cutoff:
                    self._times.popleft()

                if len(self._times) < self._rate_limit:
                    self._times.append(now)
                    return

                oldest = self._times[0]
                wait_time = max(0.0, (oldest + self._rate_window) - now)

            if wait_time > 0:
                await asyncio.sleep(wait_time)
            else:
                await asyncio.sleep(0)

    async def __aenter__(self) -> StrictSlidingWindowLimiter:
        await self.acquire()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False


class SlidingWindowTokenBudget:
    """Strict sliding window over a spend budget (e.g. provider tokens/minute).

    Guarantees: spend booked via ``acquire`` in any interval of length
    ``window`` never exceeds ``budget``. ``acquire(cost)`` blocks until the
    projected spend fits; ``record(cost)`` books spend that is only known
    after the fact (e.g. completion tokens reported at stream end) and never
    blocks, so the window may transiently exceed the budget — deliberately,
    because it reflects what the provider already counted, and subsequent
    ``acquire`` calls will wait accordingly.
    """

    def __init__(self, budget: int, window: float) -> None:
        if budget <= 0:
            raise ValueError("budget must be > 0")
        if window <= 0:
            raise ValueError("window must be > 0")

        self._budget = int(budget)
        self._window = float(window)
        self._entries: deque[tuple[float, int]] = deque()
        self._spent = 0
        self._lock = asyncio.Lock()

    def _evict(self, now: float) -> None:
        cutoff = now - self._window
        while self._entries and self._entries[0][0] <= cutoff:
            _, cost = self._entries.popleft()
            self._spent -= cost

    async def acquire(self, cost: int) -> float:
        """Reserve ``cost`` from the budget, waiting for headroom if needed.

        Returns the total time waited in seconds (0.0 when admitted at once).
        """
        if cost <= 0:
            return 0.0
        # A single request larger than the whole budget can never fit; admit
        # it against an empty window instead of blocking forever.
        cost = min(int(cost), self._budget)

        waited = 0.0
        while True:
            wait_time = 0.0
            async with self._lock:
                now = time.monotonic()
                self._evict(now)

                if self._spent + cost <= self._budget:
                    self._entries.append((now, cost))
                    self._spent += cost
                    return waited

                # Wait until enough of the oldest spend ages out of the window.
                needed = self._spent + cost - self._budget
                freed = 0
                wait_until = now
                for entry_time, entry_cost in self._entries:
                    freed += entry_cost
                    wait_until = entry_time + self._window
                    if freed >= needed:
                        break
                wait_time = max(0.0, wait_until - now)

            waited += wait_time
            await asyncio.sleep(wait_time if wait_time > 0 else 0)

    def record(self, cost: int) -> None:
        """Book already-incurred spend without blocking."""
        if cost <= 0:
            return
        self._entries.append((time.monotonic(), int(cost)))
        self._spent += int(cost)
