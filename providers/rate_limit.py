"""Global rate limiter for API requests."""

import asyncio
import random
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any, ClassVar, TypeVar

import httpx
import openai
from loguru import logger

from core.rate_limit import SlidingWindowTokenBudget, StrictSlidingWindowLimiter
from core.trace import trace_event
from providers.exceptions import RequestTooLargeError

T = TypeVar("T")

# Upper bound on any single honored ``Retry-After`` wait, so a pathological
# header can never park a request for hours. Must stay below
# RATE_LIMIT_ABSORB_BUDGET_S or a single honored wait could never fit inside
# the absorb budget.
RETRY_AFTER_MAX_S = 120.0

# Total seconds of cumulative waiting allowed across all 429 retries of one
# request before the error is surfaced. Within this budget, rate limits are
# absorbed as waits instead of user-visible failures. Kept safely below
# typical client request timeouts (~10 min for the Anthropic SDK): the stream
# emits no SSE events while absorbing, so waiting longer than the client
# would only burn retries on an already-dropped connection. This also bounds
# how long one absorbing request may hold the provider concurrency slot.
RATE_LIMIT_ABSORB_BUDGET_S = 240.0

# Number of prior 429 failures after which retries wait out the limiter's
# full rate window: early attempts stay cheap, later ones guarantee a quota
# reset.
RATE_LIMIT_WINDOW_ESCALATION_ATTEMPTS = 2


def _upstream_http_retryable(code: int) -> bool:
    """True for rate limit / upstream server failures that should backoff-retry."""
    return code == 429 or 500 <= code <= 599


def retryable_upstream_status(exc: BaseException) -> int | None:
    """Return HTTP-like status codes that qualify for reactive backoff retries.

    ``429`` plus any upstream ``5xx`` use the same exponential backoff and scoped
    limiter blocking semantics as today's rate-limit path.
    """
    if isinstance(exc, openai.RateLimitError):
        return 429
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if _upstream_http_retryable(status):
            return status
        return None
    if isinstance(exc, openai.APIError):
        status = getattr(exc, "status_code", None)
        if isinstance(status, int) and 500 <= status <= 599:
            return status
        return None
    return None


def retry_after_seconds(exc: BaseException) -> float | None:
    """Return the Retry-After delay (seconds) advertised by a rate-limited response.

    Providers such as Azure AI Foundry include a ``Retry-After`` header on 429
    responses telling clients exactly when the quota window frees up. Only the
    integer/float seconds form is parsed; the rare HTTP-date form is ignored
    (callers fall back to their own backoff schedule).
    """
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


# Transport-level failures with no HTTP status: DNS resolution blips
# (``getaddrinfo failed``), connection resets/refusals, and connect/read
# timeouts. These are transient and safe to retry at the request-open boundary
# (before any response bytes are consumed), so a momentary network hiccup does
# not surface to the client as "provider request failed".
_RETRYABLE_TRANSPORT_ERRORS: tuple[type[BaseException], ...] = (
    openai.APIConnectionError,
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadError,
    httpx.WriteError,
    httpx.RemoteProtocolError,
    httpx.PoolTimeout,
)


def is_retryable_transport_error(exc: BaseException) -> bool:
    """True for connection-class failures that carry no HTTP status code.

    ``openai.APIConnectionError`` wraps the underlying ``httpx`` transport
    error (including DNS ``getaddrinfo`` failures). Status-bearing errors such
    as ``AuthenticationError`` / ``BadRequestError`` are ``APIStatusError``
    subclasses, not ``APIConnectionError``, so they are intentionally excluded.
    """
    return isinstance(exc, _RETRYABLE_TRANSPORT_ERRORS)


class GlobalRateLimiter:
    """
    Global singleton rate limiter that blocks all requests
    when a rate limit error is encountered (reactive) and
    throttles requests (proactive) using a strict rolling window.

    Optionally enforces a max_concurrency cap: at most N provider streams
    may be open simultaneously, independent of the sliding window.

    Proactive limits - throttles requests to stay within API limits.
    Reactive limits - pauses all requests when a 429 or 5xx retry backoff is active.
    Concurrency limit - caps simultaneously open streams.
    """

    _instance: ClassVar[GlobalRateLimiter | None] = None
    _scoped_instances: ClassVar[dict[str, GlobalRateLimiter]] = {}

    def __init__(
        self,
        rate_limit: int = 40,
        rate_window: float = 60.0,
        max_concurrency: int = 5,
        token_limit: int = 0,
    ):
        # Prevent re-initialization on singleton reuse
        if hasattr(self, "_initialized"):
            return

        if rate_limit <= 0:
            raise ValueError("rate_limit must be > 0")
        if rate_window <= 0:
            raise ValueError("rate_window must be > 0")
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be > 0")
        if token_limit < 0:
            raise ValueError("token_limit must be >= 0")

        self._rate_limit = rate_limit
        self._rate_window = float(rate_window)
        self._max_concurrency = max_concurrency
        self._token_limit = int(token_limit)
        self._proactive_limiter = StrictSlidingWindowLimiter(
            self._rate_limit, self._rate_window
        )
        self._token_budget = (
            SlidingWindowTokenBudget(self._token_limit, self._rate_window)
            if self._token_limit > 0
            else None
        )
        self._blocked_until: float = 0
        self._concurrency_sem = asyncio.Semaphore(max_concurrency)
        self._initialized = True

        tokens_note = (
            f", token_limit={token_limit}/{rate_window}s" if token_limit > 0 else ""
        )
        logger.info(
            f"GlobalRateLimiter (Provider) initialized ({rate_limit} req / {rate_window}s, max_concurrency={max_concurrency}{tokens_note})"
        )

    @classmethod
    def get_instance(
        cls,
        rate_limit: int | None = None,
        rate_window: float | None = None,
        max_concurrency: int = 5,
    ) -> GlobalRateLimiter:
        """Get or create the singleton instance.

        Args:
            rate_limit: Requests per window (only used on first creation)
            rate_window: Window in seconds (only used on first creation)
            max_concurrency: Max simultaneous open streams (only used on first creation)
        """
        if cls._instance is None:
            cls._instance = cls(
                rate_limit=rate_limit or 40,
                rate_window=rate_window or 60.0,
                max_concurrency=max_concurrency,
            )
        return cls._instance

    @classmethod
    def get_scoped_instance(
        cls,
        scope: str,
        *,
        rate_limit: int | None = None,
        rate_window: float | None = None,
        max_concurrency: int = 5,
        token_limit: int = 0,
    ) -> GlobalRateLimiter:
        """Get or create a provider-scoped limiter instance."""
        if not scope:
            raise ValueError("scope must be non-empty")
        desired_rate_limit = rate_limit or 40
        desired_rate_window = float(rate_window or 60.0)
        existing = cls._scoped_instances.get(scope)
        if existing and existing.matches_config(
            desired_rate_limit, desired_rate_window, max_concurrency, token_limit
        ):
            return existing
        if existing:
            logger.info(
                "Rebuilding provider rate limiter for updated scope '{}'", scope
            )
        cls._scoped_instances[scope] = cls(
            rate_limit=desired_rate_limit,
            rate_window=desired_rate_window,
            max_concurrency=max_concurrency,
            token_limit=token_limit,
        )
        return cls._scoped_instances[scope]

    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton (for testing)."""
        cls._instance = None
        cls._scoped_instances = {}

    async def wait_if_blocked(self, estimated_tokens: int = 0) -> bool:
        """
        Wait if currently rate limited or throttle to meet quota.

        Args:
            estimated_tokens: Estimated token cost of the upcoming request,
                reserved from the token budget when one is configured.

        Returns:
            True if was reactively blocked and waited, False otherwise.
        """
        # 1. Reactive check: Wait if someone hit a reactive backoff (429/5xx retries)
        waited_reactively = False
        now = time.monotonic()
        if now < self._blocked_until:
            wait_time = self._blocked_until - now
            logger.warning(
                f"Global provider rate limit active (reactive), waiting {wait_time:.1f}s..."
            )
            await asyncio.sleep(wait_time)
            waited_reactively = True

        # 2. Proactive check: strict rolling window (no bursts beyond N in last W seconds)
        await self._acquire_proactive_slot()

        # 3. Token budget check: hold the request until the estimated spend
        # fits inside the provider's tokens-per-window quota.
        if self._token_budget is not None and estimated_tokens > 0:
            waited = await self._token_budget.acquire(estimated_tokens)
            if waited > 0:
                logger.warning(
                    "Token budget throttle: waited {:.1f}s to reserve {} tokens "
                    "({} tokens / {:.0f}s budget)",
                    waited,
                    estimated_tokens,
                    self._token_limit,
                    self._rate_window,
                )
        return waited_reactively

    def record_tokens(self, tokens: int) -> None:
        """Book provider-reported spend (e.g. completion tokens) post-hoc.

        No-op when no token budget is configured. Never blocks; the window may
        transiently exceed the budget, which simply delays future acquires.
        """
        if self._token_budget is not None and tokens > 0:
            self._token_budget.record(tokens)

    async def _acquire_proactive_slot(self) -> None:
        """
        Acquire a proactive slot enforcing a strict rolling window.

        Guarantees: at most `self._rate_limit` acquisitions in any interval of length
        `self._rate_window` (seconds).
        """
        await self._proactive_limiter.acquire()

    def set_blocked(self, seconds: float = 60) -> None:
        """
        Set global block for specified seconds (reactive).

        Args:
            seconds: How long to block (default 60s)
        """
        self._blocked_until = time.monotonic() + seconds
        logger.warning(f"Global provider rate limit set for {seconds:.1f}s (reactive)")

    def is_blocked(self) -> bool:
        """Check if currently reactively blocked."""
        return time.monotonic() < self._blocked_until

    def matches_config(
        self,
        rate_limit: int,
        rate_window: float,
        max_concurrency: int,
        token_limit: int = 0,
    ) -> bool:
        """Return whether this limiter matches the requested runtime config."""
        return (
            self._rate_limit == rate_limit
            and self._rate_window == float(rate_window)
            and self._max_concurrency == max_concurrency
            and self._token_limit == int(token_limit)
        )

    def remaining_wait(self) -> float:
        """Get remaining reactive wait time in seconds."""
        return max(0.0, self._blocked_until - time.monotonic())

    def raise_if_exceeds_token_budget(self, estimated_tokens: int) -> None:
        """Fail fast when one request is larger than the whole token budget.

        A request needing more tokens than the per-window budget can never be
        admitted -- it exceeds a full quota window -- so absorbing 429s would
        only stall for the entire absorb budget before failing anyway. Raising
        immediately turns that multi-minute hang into an instant, actionable
        error. No-op when no token budget is configured.
        """
        if self._token_limit > 0 and estimated_tokens > self._token_limit:
            raise RequestTooLargeError(
                f"Request needs ~{estimated_tokens:,} tokens but this provider "
                f"allows only {self._token_limit:,} tokens/min. Shorten the "
                "context (e.g. /compact); one request cannot exceed a single "
                "quota window."
            )

    @asynccontextmanager
    async def concurrency_slot(self) -> AsyncIterator[None]:
        """Async context manager that holds one concurrency slot for a stream.

        Blocks until a slot is available (controlled by max_concurrency).
        """
        await self._concurrency_sem.acquire()
        try:
            yield
        finally:
            self._concurrency_sem.release()

    async def execute_with_retry(
        self,
        fn: Callable[..., Any],
        *args: Any,
        max_retries: int = 3,
        base_delay: float = 2.0,
        max_delay: float = 60.0,
        jitter: float = 1.0,
        estimated_tokens: int = 0,
        rate_limit_retry_budget: float = RATE_LIMIT_ABSORB_BUDGET_S,
        **kwargs: Any,
    ) -> Any:
        """Execute an async callable with rate limiting and retry on transient limits.

        Waits for the proactive limiter before each attempt. On upstream ``5xx``
        server errors and transport-level connection failures (DNS blips,
        connection resets, connect/read timeouts), applies exponential backoff
        with jitter for at most ``max_retries`` retries.

        ``429`` responses are absorbed rather than surfaced: retries continue
        without an attempt cap until the cumulative planned wait would exceed
        ``rate_limit_retry_budget`` seconds. Each delay treats the response's
        ``Retry-After`` header as a floor on top of the backoff schedule
        (capped at ``RETRY_AFTER_MAX_S``), and from the third attempt on waits
        out the limiter's full rate window so every retry lands in a fresh
        tokens-per-window quota, regardless of what the header claimed.

        Args:
            fn: Async callable to execute.
            max_retries: Maximum ``5xx`` retry attempts after the first failure.
            base_delay: Base delay in seconds for exponential backoff.
            max_delay: Maximum backoff delay cap in seconds.
            jitter: Maximum random jitter in seconds added to each delay.
            estimated_tokens: Estimated token cost reserved from the token
                budget (when configured) before each attempt.
            rate_limit_retry_budget: Total seconds of waiting allowed across
                all ``429`` retries before giving up.

        Returns:
            The result of the callable.

        Raises:
            The last exception if all retries are exhausted.
        """
        last_exc: Exception | None = None
        attempt = 0
        rate_limit_failures = 0
        server_error_failures = 0
        waited_429_total = 0.0

        while True:
            # Note: retries re-reserve the token estimate. That is deliberately
            # conservative — a 429 means the window is saturated, so booking
            # again simply pushes the retry further out.
            await self.wait_if_blocked(estimated_tokens)

            try:
                return await fn(*args, **kwargs)
            except Exception as e:
                status = retryable_upstream_status(e)
                is_transport = status is None and is_retryable_transport_error(e)
                if status is None and not is_transport:
                    raise

                is_rate_limit = status == 429
                if is_rate_limit:
                    label = "Rate limited (429)"
                elif is_transport:
                    label = "Connection error"
                else:
                    label = f"Upstream server error ({status})"
                last_exc = e

                failures = (
                    rate_limit_failures if is_rate_limit else server_error_failures
                )
                delay = min(base_delay * (2 ** min(failures, 20)), max_delay)
                if is_rate_limit:
                    advertised = retry_after_seconds(e)
                    if advertised is not None:
                        # Floor, not ceiling: Azure Foundry advertises
                        # ``Retry-After: 1`` while its token quota only frees
                        # on the 60s window renewal, so a small header value
                        # must never shrink the backoff schedule.
                        delay = min(max(delay, advertised), RETRY_AFTER_MAX_S)
                    if rate_limit_failures >= RATE_LIMIT_WINDOW_ESCALATION_ATTEMPTS:
                        # Only a full window flush guarantees a
                        # tokens-per-window quota has reset.
                        delay = max(delay, self._rate_window)
                delay += random.uniform(0, jitter)

                if is_rate_limit:
                    if waited_429_total + delay > rate_limit_retry_budget:
                        logger.warning(
                            "{} retry budget exhausted after {:.0f}s of waits "
                            "(attempts={})",
                            label,
                            waited_429_total,
                            attempt + 1,
                        )
                        break
                    waited_429_total += delay
                    rate_limit_failures += 1
                else:
                    server_error_failures += 1
                    if server_error_failures > max_retries:
                        logger.warning(
                            "{} retry exhausted after {} retries (attempts={})",
                            label,
                            max_retries,
                            attempt + 1,
                        )
                        break

                attempt += 1
                logger.warning(
                    "{}, attempt {}. Retrying in {:.1f}s...",
                    label,
                    attempt,
                    delay,
                )
                trace_event(
                    stage="provider",
                    event="provider.retry.scheduled",
                    source="provider",
                    status_code=status,
                    attempt=attempt,
                    rate_limit_wait_budget_left_s=(
                        round(rate_limit_retry_budget - waited_429_total, 1)
                        if is_rate_limit
                        else None
                    ),
                    delay_s=round(delay, 3),
                )
                self.set_blocked(delay)
                await asyncio.sleep(delay)

        assert last_exc is not None
        raise last_exc
