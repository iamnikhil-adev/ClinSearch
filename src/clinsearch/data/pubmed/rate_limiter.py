"""Thread-safe, process-local rate limiter for NCBI API requests."""

import threading
import time
from collections.abc import Callable


class RateLimiter:
    """Enforces a maximum request rate per second using process-local locking.

    Supports dependency injection for time and sleep functions to ensure
    deterministic, non-blocking unit testing.
    """

    def __init__(
        self,
        requests_per_second: float,
        *,
        time_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if requests_per_second <= 0:
            raise ValueError("requests_per_second must be strictly positive.")

        self._interval: float = 1.0 / requests_per_second
        self._time_fn = time_fn
        self._sleep_fn = sleep_fn
        self._lock = threading.Lock()
        self._last_request_time: float = 0.0

    @property
    def interval(self) -> float:
        """Return the interval in seconds between consecutive allowed requests."""
        return self._interval

    def acquire(self) -> None:
        """Wait until a request slot is available under the rate limit ceiling."""
        with self._lock:
            now = self._time_fn()
            target_time = (
                max(now, self._last_request_time + self._interval)
                if self._last_request_time > 0
                else now
            )
            sleep_needed = target_time - now
            if sleep_needed > 0:
                self._sleep_fn(sleep_needed)
            self._last_request_time = target_time
