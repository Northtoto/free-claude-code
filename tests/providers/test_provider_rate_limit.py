import asyncio
import time

import pytest
import pytest_asyncio

from providers.rate_limit import GlobalRateLimiter


class TestProviderRateLimiter:
    """Tests for providers.rate_limit.GlobalRateLimiter."""

    @pytest_asyncio.fixture(autouse=True)
    async def reset_limiter(self):
        """Reset singleton before each test."""
        GlobalRateLimiter.reset_instance()
        yield
        GlobalRateLimiter.reset_instance()

    @pytest.mark.asyncio
    async def test_proactive_throttling(self):
        """
        Test proactive throttling.
        Logic ported from verify_provider_limiter.py
        """
        # Re-init with tight limits: 1 request per 0.25 second
        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(rate_limit=1, rate_window=0.25)

        start_time = time.monotonic()

        async def call_limiter():
            await limiter.wait_if_blocked()
            return time.monotonic()

        # 5 requests.
        # R0 -> 0s
        # R1 -> 0.25s
        # R2 -> 0.50s
        # R3 -> 0.75s
        # R4 -> 1.00s
        results = [await call_limiter() for _ in range(5)]

        total_time = time.monotonic() - start_time

        assert len(results) == 5
        # Should take at least ~1.0s
        assert total_time >= 0.9, f"Throttling failed, took too fast: {total_time:.2f}s"

    @pytest.mark.asyncio
    async def test_reactive_blocking(self):
        """
        Test reactive blocking when set_blocked is called.
        Logic ported from verify_provider_limiter.py
        """
        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance()

        start_time = time.monotonic()

        # Manually block for 1.5s
        block_time = 1.5
        limiter.set_blocked(block_time)

        assert limiter.is_blocked()

        async def call_limiter():
            return await limiter.wait_if_blocked()

        # Run 2 calls concurrently
        # They should both wait for the block time
        results = await asyncio.gather(call_limiter(), call_limiter())

        total_time = time.monotonic() - start_time

        # Both should report having waited reactively
        assert all(results) is True
        assert total_time >= block_time - 0.1, (
            f"Reactive block failed, took {total_time:.2f}s"
        )

    @pytest.mark.asyncio
    async def test_set_blocked_zero_immediately_unblocks(self):
        """set_blocked(0) should not actually block."""
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=60)
        limiter.set_blocked(0)

        # Should not be blocked since 0 seconds from now is already past
        await asyncio.sleep(0.01)
        assert limiter.is_blocked() is False
        assert limiter.remaining_wait() == 0

    @pytest.mark.asyncio
    async def test_remaining_wait_when_not_blocked(self):
        """remaining_wait() should return 0 when not blocked."""
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=60)
        assert limiter.remaining_wait() == 0

    @pytest.mark.asyncio
    async def test_remaining_wait_decreases(self):
        """remaining_wait() should decrease over time."""
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=60)
        limiter.set_blocked(2.0)

        wait1 = limiter.remaining_wait()
        assert wait1 > 1.5

        await asyncio.sleep(0.5)
        wait2 = limiter.remaining_wait()
        assert wait2 < wait1

    @pytest.mark.asyncio
    async def test_is_blocked_false_initially(self):
        """is_blocked() should be False for a fresh limiter."""
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=60)
        assert limiter.is_blocked() is False

    @pytest.mark.asyncio
    async def test_high_rate_limit_no_throttling(self):
        """Very high rate limit should not cause throttling."""
        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(rate_limit=10000, rate_window=60)

        start = time.monotonic()
        for _ in range(20):
            await limiter.wait_if_blocked()
        duration = time.monotonic() - start

        # 20 requests with 10000 limit should be near-instant
        assert duration < 1.0, f"High rate limit caused throttling: {duration:.2f}s"

    @pytest.mark.asyncio
    async def test_singleton_pattern(self):
        """get_instance should return the same object."""
        limiter1 = GlobalRateLimiter.get_instance(rate_limit=10, rate_window=1)
        limiter2 = GlobalRateLimiter.get_instance()
        assert limiter1 is limiter2

    @pytest.mark.asyncio
    async def test_reset_instance(self):
        """reset_instance should allow creating a new instance."""
        limiter1 = GlobalRateLimiter.get_instance(rate_limit=10, rate_window=1)
        GlobalRateLimiter.reset_instance()
        limiter2 = GlobalRateLimiter.get_instance(rate_limit=20, rate_window=2)
        assert limiter1 is not limiter2

    @pytest.mark.asyncio
    async def test_wait_if_blocked_returns_false_when_not_blocked(self):
        """wait_if_blocked should return False when not reactively blocked."""
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=60)
        result = await limiter.wait_if_blocked()
        assert result is False

    @pytest.mark.asyncio
    async def test_proactive_strict_rolling_window(self):
        """
        Proactive limiter should enforce a strict rolling window:
        for any i, t[i+rate_limit] - t[i] >= rate_window (within tolerance).
        """
        GlobalRateLimiter.reset_instance()
        rate_limit = 2
        rate_window = 0.5
        limiter = GlobalRateLimiter.get_instance(
            rate_limit=rate_limit, rate_window=rate_window
        )

        acquired: list[float] = []

        async def acquire():
            await limiter.wait_if_blocked()
            acquired.append(time.monotonic())

        # Trigger concurrency; without strict rolling windows, this can burst.
        await asyncio.gather(*(acquire() for _ in range(5)))

        acquired.sort()
        assert len(acquired) == 5

        tolerance = 0.05
        for i in range(len(acquired) - rate_limit):
            assert acquired[i + rate_limit] - acquired[i] >= rate_window - tolerance, (
                f"Rolling window violated at i={i}: "
                f"dt={acquired[i + rate_limit] - acquired[i]:.3f}s"
            )

    @pytest.mark.asyncio
    async def test_init_rate_limit_zero_raises(self):
        """rate_limit <= 0 raises ValueError."""
        GlobalRateLimiter.reset_instance()
        with pytest.raises(ValueError, match="rate_limit must be > 0"):
            GlobalRateLimiter(rate_limit=0, rate_window=60)

    @pytest.mark.asyncio
    async def test_init_rate_window_zero_raises(self):
        """rate_window <= 0 raises ValueError."""
        GlobalRateLimiter.reset_instance()
        with pytest.raises(ValueError, match="rate_window must be > 0"):
            GlobalRateLimiter(rate_limit=10, rate_window=0)

    @pytest.mark.asyncio
    async def test_execute_with_retry_exhaust_retries_raises(self):
        """When all 429 retries exhausted, last exception is raised."""
        import openai
        from httpx import Request, Response

        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=60)

        def make_429():
            return openai.RateLimitError(
                "rate limited",
                response=Response(429, request=Request("POST", "http://x")),
                body={},
            )

        async def fail():
            raise make_429()

        with pytest.raises(openai.RateLimitError):
            await limiter.execute_with_retry(
                fail,
                max_retries=2,
                base_delay=0.01,
                max_delay=0.1,
                jitter=0,
                rate_limit_retry_budget=0.05,
            )

    @pytest.mark.asyncio
    async def test_execute_with_retry_succeeds_on_retry(self):
        """429 then success returns result."""
        import openai
        from httpx import Request, Response

        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=60)

        def make_429():
            return openai.RateLimitError(
                "rate limited",
                response=Response(429, request=Request("POST", "http://x")),
                body={},
            )

        call_count = 0

        async def fail_then_ok():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise make_429()
            return "ok"

        result = await limiter.execute_with_retry(
            fail_then_ok, max_retries=2, base_delay=0.01, max_delay=0.1, jitter=0
        )
        assert result == "ok"
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_execute_with_retry_succeeds_on_httpx_429(self):
        """HTTP 429 as httpx.HTTPStatusError then success returns result."""
        import httpx
        from httpx import Request, Response

        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=60)

        call_count = 0

        async def fail_then_ok():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                r = Response(429, request=Request("POST", "http://x"), text="slow")
                raise httpx.HTTPStatusError(
                    "Too Many Requests", request=r.request, response=r
                )
            return "ok"

        result = await limiter.execute_with_retry(
            fail_then_ok, max_retries=2, base_delay=0.01, max_delay=0.1, jitter=0
        )
        assert result == "ok"
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_execute_with_retry_honors_retry_after_header(self, monkeypatch):
        """429 retry delay follows the response's Retry-After header."""
        import asyncio

        import openai
        from httpx import Request, Response

        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=60)

        delays: list[float] = []
        real_sleep = asyncio.sleep

        async def record_sleep(delay: float) -> None:
            delays.append(delay)
            await real_sleep(0)

        monkeypatch.setattr("providers.rate_limit.asyncio.sleep", record_sleep)

        call_count = 0

        async def fail_then_ok():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise openai.RateLimitError(
                    "rate limited",
                    response=Response(
                        429,
                        request=Request("POST", "http://x"),
                        headers={"retry-after": "37"},
                    ),
                    body={},
                )
            return "ok"

        result = await limiter.execute_with_retry(
            fail_then_ok, max_retries=2, base_delay=0.01, max_delay=0.1, jitter=0
        )
        assert result == "ok"
        assert call_count == 2
        # First recorded sleep is the retry delay: the advertised 37s, not
        # the 0.01s exponential backoff.
        assert delays[0] == pytest.approx(37.0)

    @pytest.mark.asyncio
    async def test_execute_with_retry_final_429_retry_waits_rate_window(
        self, monkeypatch
    ):
        """Without Retry-After, the final 429 retry waits out the full window."""
        import asyncio

        import openai
        from httpx import Request, Response

        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=42)

        delays: list[float] = []
        real_sleep = asyncio.sleep

        async def record_sleep(delay: float) -> None:
            delays.append(delay)
            await real_sleep(0)

        monkeypatch.setattr("providers.rate_limit.asyncio.sleep", record_sleep)

        def make_429():
            return openai.RateLimitError(
                "rate limited",
                response=Response(429, request=Request("POST", "http://x")),
                body={},
            )

        async def always_fail():
            raise make_429()

        with pytest.raises(openai.RateLimitError):
            await limiter.execute_with_retry(
                always_fail, max_retries=2, base_delay=0.01, max_delay=0.1, jitter=0
            )
        # First retry keeps short backoff; the final retry escalates to the
        # limiter's full rate window so the quota can actually reset.
        assert delays[0] == pytest.approx(0.01)
        assert max(delays) == pytest.approx(42.0)

    @pytest.mark.parametrize("bad_header", ["soon", "-5"])
    @pytest.mark.asyncio
    async def test_execute_with_retry_invalid_retry_after_falls_back(
        self, monkeypatch, bad_header
    ):
        """Unparseable or negative Retry-After falls back to exponential backoff."""
        import asyncio

        import openai
        from httpx import Request, Response

        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=60)

        delays: list[float] = []
        real_sleep = asyncio.sleep

        async def record_sleep(delay: float) -> None:
            delays.append(delay)
            await real_sleep(0)

        monkeypatch.setattr("providers.rate_limit.asyncio.sleep", record_sleep)

        call_count = 0

        async def fail_then_ok():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise openai.RateLimitError(
                    "rate limited",
                    response=Response(
                        429,
                        request=Request("POST", "http://x"),
                        headers={"retry-after": bad_header},
                    ),
                    body={},
                )
            return "ok"

        result = await limiter.execute_with_retry(
            fail_then_ok, max_retries=2, base_delay=0.01, max_delay=0.1, jitter=0
        )
        assert result == "ok"
        assert delays[0] == pytest.approx(0.01)

    @pytest.mark.asyncio
    async def test_execute_with_retry_tiny_retry_after_keeps_backoff(self, monkeypatch):
        """A small Retry-After (e.g. Azure Foundry's ``1``) must not shrink backoff."""
        import asyncio

        import openai
        from httpx import Request, Response

        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=60)

        delays: list[float] = []
        real_sleep = asyncio.sleep

        async def record_sleep(delay: float) -> None:
            delays.append(delay)
            await real_sleep(0)

        monkeypatch.setattr("providers.rate_limit.asyncio.sleep", record_sleep)

        call_count = 0

        async def fail_then_ok():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise openai.RateLimitError(
                    "rate limited",
                    response=Response(
                        429,
                        request=Request("POST", "http://x"),
                        headers={"retry-after": "1"},
                    ),
                    body={},
                )
            return "ok"

        result = await limiter.execute_with_retry(
            fail_then_ok, max_retries=3, base_delay=8.0, max_delay=60.0, jitter=0
        )
        assert result == "ok"
        # The advertised 1s is a floor, not a ceiling: keep the 8s backoff.
        assert delays[0] == pytest.approx(8.0)

    @pytest.mark.asyncio
    async def test_execute_with_retry_final_429_waits_window_despite_retry_after(
        self, monkeypatch
    ):
        """Even with a (bogus) Retry-After, the final retry waits the full window."""
        import asyncio

        import openai
        from httpx import Request, Response

        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=42)

        delays: list[float] = []
        real_sleep = asyncio.sleep

        async def record_sleep(delay: float) -> None:
            delays.append(delay)
            await real_sleep(0)

        monkeypatch.setattr("providers.rate_limit.asyncio.sleep", record_sleep)

        def make_429():
            return openai.RateLimitError(
                "rate limited",
                response=Response(
                    429,
                    request=Request("POST", "http://x"),
                    headers={"retry-after": "1"},
                ),
                body={},
            )

        async def always_fail():
            raise make_429()

        with pytest.raises(openai.RateLimitError):
            await limiter.execute_with_retry(
                always_fail, max_retries=2, base_delay=0.01, max_delay=0.1, jitter=0
            )
        # Token-per-minute quotas only free on window renewal, regardless of
        # the header, so the last retry must escalate to the full window.
        assert max(delays) == pytest.approx(42.0)

    @pytest.mark.asyncio
    async def test_execute_with_retry_huge_retry_after_is_capped(self, monkeypatch):
        """An absurd Retry-After is capped so requests never hang for hours."""
        import asyncio

        import openai
        from httpx import Request, Response

        from providers.rate_limit import RETRY_AFTER_MAX_S

        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=60)

        delays: list[float] = []
        real_sleep = asyncio.sleep

        async def record_sleep(delay: float) -> None:
            delays.append(delay)
            await real_sleep(0)

        monkeypatch.setattr("providers.rate_limit.asyncio.sleep", record_sleep)

        call_count = 0

        async def fail_then_ok():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise openai.RateLimitError(
                    "rate limited",
                    response=Response(
                        429,
                        request=Request("POST", "http://x"),
                        headers={"retry-after": "9000"},
                    ),
                    body={},
                )
            return "ok"

        result = await limiter.execute_with_retry(
            fail_then_ok, max_retries=3, base_delay=0.01, max_delay=0.1, jitter=0
        )
        assert result == "ok"
        assert delays[0] == pytest.approx(RETRY_AFTER_MAX_S)

    @pytest.mark.asyncio
    async def test_execute_with_retry_absorbs_many_429s_until_success(
        self, monkeypatch
    ):
        """429s beyond the old 4-attempt cap are absorbed until success."""
        import asyncio

        import openai
        from httpx import Request, Response

        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=42)

        delays: list[float] = []
        real_sleep = asyncio.sleep

        async def record_sleep(delay: float) -> None:
            delays.append(delay)
            await real_sleep(0)

        monkeypatch.setattr("providers.rate_limit.asyncio.sleep", record_sleep)
        # Keep the reactive block out of the way so `delays` records only the
        # retry schedule, not the follow-up reactive wait echoing it.
        monkeypatch.setattr(limiter, "set_blocked", lambda *_: None)

        call_count = 0

        async def fail_seven_then_ok():
            nonlocal call_count
            call_count += 1
            if call_count <= 7:
                raise openai.RateLimitError(
                    "rate limited",
                    response=Response(
                        429,
                        request=Request("POST", "http://x"),
                        headers={"retry-after": "1"},
                    ),
                    body={},
                )
            return "ok"

        result = await limiter.execute_with_retry(
            fail_seven_then_ok,
            max_retries=3,
            base_delay=0.01,
            max_delay=0.1,
            jitter=0,
        )
        assert result == "ok"
        assert call_count == 8
        # Later retries escalate to full-window waits so each attempt lands
        # in a fresh token quota window.
        assert delays[-1] == pytest.approx(42.0)

    @pytest.mark.asyncio
    async def test_execute_with_retry_429_budget_exhausted_raises(self, monkeypatch):
        """A permanent 429 gives up only once the cumulative wait budget is spent."""
        import asyncio

        import openai
        from httpx import Request, Response

        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=42)

        delays: list[float] = []
        real_sleep = asyncio.sleep

        async def record_sleep(delay: float) -> None:
            delays.append(delay)
            await real_sleep(0)

        monkeypatch.setattr("providers.rate_limit.asyncio.sleep", record_sleep)
        # Keep the reactive block out of the way so `delays` records only the
        # retry schedule, not the follow-up reactive wait echoing it.
        monkeypatch.setattr(limiter, "set_blocked", lambda *_: None)

        async def always_fail():
            raise openai.RateLimitError(
                "rate limited",
                response=Response(429, request=Request("POST", "http://x")),
                body={},
            )

        budget = 100.0
        with pytest.raises(openai.RateLimitError):
            await limiter.execute_with_retry(
                always_fail,
                max_retries=3,
                base_delay=0.01,
                max_delay=0.1,
                jitter=0,
                rate_limit_retry_budget=budget,
            )
        # Waits escalate to the window and keep going past the old 4-attempt
        # cap, but total planned waiting never exceeds the budget.
        assert len(delays) > 3
        assert delays[-1] == pytest.approx(42.0)
        assert sum(delays) <= budget

    @pytest.mark.asyncio
    async def test_execute_with_retry_mixed_429_and_5xx_sequences(self, monkeypatch):
        """429 and 5xx failures keep independent backoff schedules and bounds."""
        import openai
        from httpx import Request, Response

        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=42)

        delays: list[float] = []
        real_sleep = asyncio.sleep

        async def record_sleep(delay: float) -> None:
            delays.append(delay)
            await real_sleep(0)

        monkeypatch.setattr("providers.rate_limit.asyncio.sleep", record_sleep)
        # Keep the reactive block out of the way so `delays` records only the
        # retry schedule, not the follow-up reactive wait echoing it.
        monkeypatch.setattr(limiter, "set_blocked", lambda *_: None)

        def make_429():
            return openai.RateLimitError(
                "rate limited",
                response=Response(429, request=Request("POST", "http://x")),
                body={},
            )

        def make_500():
            return openai.InternalServerError(
                "unavailable",
                response=Response(500, request=Request("POST", "http://x")),
                body={},
            )

        errors = [make_500(), make_500(), make_429(), make_429(), make_429()]

        async def fail_then_ok():
            if errors:
                raise errors.pop(0)
            return "ok"

        result = await limiter.execute_with_retry(
            fail_then_ok, max_retries=3, base_delay=0.01, max_delay=0.1, jitter=0
        )
        assert result == "ok"
        # 5xx failures back off on their own schedule (0.01, 0.02). The first
        # two 429s stay on their own cheap schedule too, NOT escalated by the
        # earlier 5xx failures; only the third 429 waits the full rate window.
        assert delays == pytest.approx([0.01, 0.02, 0.01, 0.02, 42.0])

    @pytest.mark.parametrize("status_code", [500, 502, 503, 504])
    @pytest.mark.asyncio
    async def test_execute_with_retry_succeeds_on_openai_internal_server_error_5xx(
        self, status_code
    ):
        """5xx as openai.InternalServerError then success."""
        import openai
        from httpx import Request, Response

        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=60)

        def make_upstream_error():
            return openai.InternalServerError(
                "unavailable",
                response=Response(status_code, request=Request("POST", "http://x")),
                body={},
            )

        call_count = 0

        async def fail_then_ok():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise make_upstream_error()
            return "ok"

        result = await limiter.execute_with_retry(
            fail_then_ok, max_retries=2, base_delay=0.01, max_delay=0.1, jitter=0
        )
        assert result == "ok"
        assert call_count == 2

    @pytest.mark.parametrize("status_code", [500, 502, 503, 504])
    @pytest.mark.asyncio
    async def test_execute_with_retry_succeeds_on_httpx_5xx(self, status_code):
        """HTTP 5xx as httpx.HTTPStatusError then success."""
        import httpx
        from httpx import Request, Response

        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=60)

        call_count = 0

        async def fail_then_ok():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                r = Response(
                    status_code, request=Request("POST", "http://x"), text="error"
                )
                raise httpx.HTTPStatusError(
                    "Server Error", request=r.request, response=r
                )
            return "ok"

        result = await limiter.execute_with_retry(
            fail_then_ok, max_retries=2, base_delay=0.01, max_delay=0.1, jitter=0
        )
        assert result == "ok"
        assert call_count == 2

    @pytest.mark.parametrize("status_code", [500, 502, 503, 504])
    @pytest.mark.asyncio
    async def test_execute_with_retry_exhaust_openai_5xx_raises(self, status_code):
        """When all 5xx retries exhausted (OpenAI SDK), last InternalServerError is raised."""
        import openai
        from httpx import Request, Response

        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=60)

        exc = openai.InternalServerError(
            "unavailable",
            response=Response(status_code, request=Request("POST", "http://x")),
            body={},
        )

        async def always_fail():
            raise exc

        with pytest.raises(openai.InternalServerError):
            await limiter.execute_with_retry(
                always_fail, max_retries=2, base_delay=0.01, max_delay=0.1, jitter=0
            )

    @pytest.mark.asyncio
    async def test_execute_with_retry_httpx_400_raises_immediately(self):
        """Non-retryable 4xx is not wrapped by execute_with_retry loop."""
        import httpx
        from httpx import Request, Response

        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=60)

        call_count = 0

        async def bad_request():
            nonlocal call_count
            call_count += 1
            r = Response(400, request=Request("POST", "http://x"), text="bad request")
            raise httpx.HTTPStatusError("Bad Request", request=r.request, response=r)

        with pytest.raises(httpx.HTTPStatusError):
            await limiter.execute_with_retry(
                bad_request,
                max_retries=2,
                base_delay=0.01,
                max_delay=0.1,
                jitter=0,
            )

        assert call_count == 1

    @pytest.mark.asyncio
    async def test_execute_with_retry_recovers_from_connection_error(self, monkeypatch):
        """A transient connection error (e.g. DNS blip) is retried, not surfaced."""
        import openai
        from httpx import Request

        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=60)

        real_sleep = asyncio.sleep

        async def record_sleep(delay: float) -> None:
            await real_sleep(0)

        monkeypatch.setattr("providers.rate_limit.asyncio.sleep", record_sleep)

        call_count = 0

        async def fail_twice_then_ok():
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                raise openai.APIConnectionError(request=Request("POST", "http://x"))
            return "ok"

        result = await limiter.execute_with_retry(
            fail_twice_then_ok,
            max_retries=3,
            base_delay=0.01,
            max_delay=0.1,
            jitter=0,
        )
        assert result == "ok"
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_execute_with_retry_connection_error_bounded_by_max_retries(
        self, monkeypatch
    ):
        """A permanent connection error gives up after max_retries, then raises."""
        import openai
        from httpx import Request

        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=60)

        real_sleep = asyncio.sleep

        async def record_sleep(delay: float) -> None:
            await real_sleep(0)

        monkeypatch.setattr("providers.rate_limit.asyncio.sleep", record_sleep)

        call_count = 0

        async def always_fail():
            nonlocal call_count
            call_count += 1
            raise openai.APIConnectionError(request=Request("POST", "http://x"))

        with pytest.raises(openai.APIConnectionError):
            await limiter.execute_with_retry(
                always_fail,
                max_retries=3,
                base_delay=0.01,
                max_delay=0.1,
                jitter=0,
            )
        # Bounded like 5xx: initial attempt + max_retries retries.
        assert call_count == 4

    @pytest.mark.asyncio
    async def test_execute_with_retry_httpx_connect_error_retried(self, monkeypatch):
        """Raw httpx.ConnectError (native Anthropic path) is also retried."""
        import httpx
        from httpx import Request

        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(rate_limit=100, rate_window=60)

        real_sleep = asyncio.sleep

        async def record_sleep(delay: float) -> None:
            await real_sleep(0)

        monkeypatch.setattr("providers.rate_limit.asyncio.sleep", record_sleep)

        call_count = 0

        async def fail_then_ok():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise httpx.ConnectError(
                    "getaddrinfo failed", request=Request("POST", "http://x")
                )
            return "ok"

        result = await limiter.execute_with_retry(
            fail_then_ok, max_retries=3, base_delay=0.01, max_delay=0.1, jitter=0
        )
        assert result == "ok"
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_raise_if_exceeds_token_budget_over_limit(self):
        """A request larger than the whole token budget fails fast."""
        from providers.exceptions import RequestTooLargeError

        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter(rate_limit=100, rate_window=60, token_limit=1000)
        limiter.raise_if_exceeds_token_budget(999)
        limiter.raise_if_exceeds_token_budget(1000)
        with pytest.raises(RequestTooLargeError):
            limiter.raise_if_exceeds_token_budget(1001)

    @pytest.mark.asyncio
    async def test_raise_if_exceeds_token_budget_noop_without_limit(self):
        """With no token budget configured, the check never fires."""
        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter(rate_limit=100, rate_window=60)
        limiter.raise_if_exceeds_token_budget(10_000_000)

    @pytest.mark.asyncio
    async def test_max_concurrency_zero_raises(self):
        """max_concurrency <= 0 raises ValueError."""
        GlobalRateLimiter.reset_instance()
        with pytest.raises(ValueError, match="max_concurrency must be > 0"):
            GlobalRateLimiter(rate_limit=10, rate_window=60, max_concurrency=0)

    @pytest.mark.asyncio
    async def test_concurrency_slot_limits_simultaneous_streams(self):
        """At most max_concurrency streams can hold a slot simultaneously."""
        GlobalRateLimiter.reset_instance()
        max_concurrency = 2
        limiter = GlobalRateLimiter.get_instance(
            rate_limit=100, rate_window=60, max_concurrency=max_concurrency
        )

        peak_concurrent = 0
        current_concurrent = 0
        lock = asyncio.Lock()

        async def stream_task(hold_time: float) -> None:
            nonlocal peak_concurrent, current_concurrent
            async with limiter.concurrency_slot():
                async with lock:
                    current_concurrent += 1
                    if current_concurrent > peak_concurrent:
                        peak_concurrent = current_concurrent
                await asyncio.sleep(hold_time)
                async with lock:
                    current_concurrent -= 1

        # Launch 5 tasks that each hold the slot; only 2 can be active at once
        await asyncio.gather(*(stream_task(0.05) for _ in range(5)))

        assert peak_concurrent <= max_concurrency, (
            f"Concurrency exceeded: peak={peak_concurrent}, max={max_concurrency}"
        )

    @pytest.mark.asyncio
    async def test_concurrency_slot_releases_on_exception(self):
        """Slot is released even when the body raises an exception."""
        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(
            rate_limit=100, rate_window=60, max_concurrency=1
        )
        assert limiter._concurrency_sem is not None

        with pytest.raises(RuntimeError):
            async with limiter.concurrency_slot():
                raise RuntimeError("boom")

        # Semaphore value should be restored (1 available again)
        assert limiter._concurrency_sem._value == 1

    @pytest.mark.asyncio
    async def test_get_instance_passes_max_concurrency(self):
        """get_instance forwards max_concurrency to the singleton."""
        GlobalRateLimiter.reset_instance()
        limiter = GlobalRateLimiter.get_instance(
            rate_limit=10, rate_window=60, max_concurrency=3
        )
        assert limiter._concurrency_sem is not None
        assert limiter._concurrency_sem._value == 3

    @pytest.mark.asyncio
    async def test_scoped_instances_are_isolated(self):
        """Provider-scoped limiters do not share reactive block state."""
        GlobalRateLimiter.reset_instance()
        nim = GlobalRateLimiter.get_scoped_instance(
            "nvidia_nim", rate_limit=10, rate_window=60
        )
        openrouter = GlobalRateLimiter.get_scoped_instance(
            "open_router", rate_limit=20, rate_window=30
        )

        assert nim is not openrouter
        nim.set_blocked(1.0)

        assert nim.is_blocked() is True
        assert openrouter.is_blocked() is False


class TestSlidingWindowTokenBudget:
    """Tests for core.rate_limit.SlidingWindowTokenBudget."""

    @pytest.mark.asyncio
    async def test_acquire_within_budget_is_instant(self):
        from core.rate_limit import SlidingWindowTokenBudget

        budget = SlidingWindowTokenBudget(budget=1000, window=60)
        waited = await budget.acquire(400)
        assert waited == 0.0
        waited = await budget.acquire(600)
        assert waited == 0.0

    @pytest.mark.asyncio
    async def test_acquire_over_budget_waits_for_window(self):
        from core.rate_limit import SlidingWindowTokenBudget

        budget = SlidingWindowTokenBudget(budget=100, window=0.3)
        await budget.acquire(80)
        start = time.monotonic()
        waited = await budget.acquire(50)  # 80+50 > 100 -> must wait ~0.3s
        elapsed = time.monotonic() - start
        assert waited > 0
        assert elapsed >= 0.25

    @pytest.mark.asyncio
    async def test_record_spend_delays_next_acquire(self):
        from core.rate_limit import SlidingWindowTokenBudget

        budget = SlidingWindowTokenBudget(budget=100, window=0.3)
        budget.record(90)  # post-hoc spend fills the window
        start = time.monotonic()
        await budget.acquire(50)
        elapsed = time.monotonic() - start
        assert elapsed >= 0.25

    @pytest.mark.asyncio
    async def test_oversized_cost_clamped_to_budget(self):
        from core.rate_limit import SlidingWindowTokenBudget

        budget = SlidingWindowTokenBudget(budget=100, window=0.3)
        # A cost larger than the whole budget is admitted against an empty
        # window instead of blocking forever.
        waited = await budget.acquire(500)
        assert waited == 0.0

    @pytest.mark.asyncio
    async def test_invalid_params_raise(self):
        from core.rate_limit import SlidingWindowTokenBudget

        with pytest.raises(ValueError, match="budget must be > 0"):
            SlidingWindowTokenBudget(budget=0, window=60)
        with pytest.raises(ValueError, match="window must be > 0"):
            SlidingWindowTokenBudget(budget=100, window=0)


class TestGlobalRateLimiterTokenBudget:
    """Token budget integration on GlobalRateLimiter."""

    @pytest_asyncio.fixture(autouse=True)
    async def reset_limiter(self):
        GlobalRateLimiter.reset_instance()
        yield
        GlobalRateLimiter.reset_instance()

    @pytest.mark.asyncio
    async def test_wait_if_blocked_throttles_on_token_budget(self):
        limiter = GlobalRateLimiter(
            rate_limit=100, rate_window=0.3, max_concurrency=5, token_limit=100
        )
        await limiter.wait_if_blocked(estimated_tokens=80)
        start = time.monotonic()
        await limiter.wait_if_blocked(estimated_tokens=50)
        elapsed = time.monotonic() - start
        assert elapsed >= 0.25

    @pytest.mark.asyncio
    async def test_record_tokens_counts_against_budget(self):
        limiter = GlobalRateLimiter(
            rate_limit=100, rate_window=0.3, max_concurrency=5, token_limit=100
        )
        limiter.record_tokens(90)
        start = time.monotonic()
        await limiter.wait_if_blocked(estimated_tokens=50)
        elapsed = time.monotonic() - start
        assert elapsed >= 0.25

    @pytest.mark.asyncio
    async def test_token_limit_zero_disables_throttle(self):
        limiter = GlobalRateLimiter(
            rate_limit=100, rate_window=0.3, max_concurrency=5, token_limit=0
        )
        limiter.record_tokens(10_000)  # no-op without a budget
        start = time.monotonic()
        await limiter.wait_if_blocked(estimated_tokens=10_000)
        elapsed = time.monotonic() - start
        assert elapsed < 0.2

    @pytest.mark.asyncio
    async def test_scoped_instance_rebuilds_on_token_limit_change(self):
        first = GlobalRateLimiter.get_scoped_instance(
            "azure_foundry", rate_limit=15, rate_window=60, token_limit=0
        )
        second = GlobalRateLimiter.get_scoped_instance(
            "azure_foundry", rate_limit=15, rate_window=60, token_limit=18000
        )
        assert first is not second
        third = GlobalRateLimiter.get_scoped_instance(
            "azure_foundry", rate_limit=15, rate_window=60, token_limit=18000
        )
        assert second is third

    @pytest.mark.asyncio
    async def test_execute_with_retry_reserves_estimated_tokens(self):
        limiter = GlobalRateLimiter(
            rate_limit=100, rate_window=0.3, max_concurrency=5, token_limit=100
        )

        async def ok():
            return "ok"

        await limiter.execute_with_retry(ok, estimated_tokens=80)
        start = time.monotonic()
        await limiter.execute_with_retry(ok, estimated_tokens=50)
        elapsed = time.monotonic() - start
        assert elapsed >= 0.25
