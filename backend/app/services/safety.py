"""In-memory call safety guards: duplicate protection and rate limiting.

State is process-local, which is sufficient for a single local dev server.
A shared store (e.g. Redis) is needed before running multiple workers.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

Clock = Callable[[], float]


@dataclass
class CallGuard:
    rate_limit_max: int
    rate_limit_window: float
    recipient_cooldown: float
    clock: Clock = time.monotonic
    idempotency_ttl: float = 24 * 3600

    _seen_keys: dict[str, float] = field(default_factory=dict)
    _in_flight: set[str] = field(default_factory=set)
    _last_attempt: dict[str, float] = field(default_factory=dict)
    _attempts: deque[float] = field(default_factory=deque)

    # -- idempotency ---------------------------------------------------------
    def key_already_used(self, key: str) -> bool:
        self._expire_keys()
        return key in self._seen_keys

    def remember_key(self, key: str) -> None:
        self._seen_keys[key] = self.clock()

    def _expire_keys(self) -> None:
        cutoff = self.clock() - self.idempotency_ttl
        for k in [k for k, t in self._seen_keys.items() if t < cutoff]:
            del self._seen_keys[k]

    # -- per-recipient -------------------------------------------------------
    def is_in_flight(self, number: str) -> bool:
        return number in self._in_flight

    def cooldown_remaining(self, number: str) -> float:
        last = self._last_attempt.get(number)
        if last is None:
            return 0.0
        return max(0.0, self.recipient_cooldown - (self.clock() - last))

    # -- global rate limit ---------------------------------------------------
    def rate_limit_retry_after(self) -> float:
        now = self.clock()
        while self._attempts and now - self._attempts[0] >= self.rate_limit_window:
            self._attempts.popleft()
        if len(self._attempts) < self.rate_limit_max:
            return 0.0
        return self.rate_limit_window - (now - self._attempts[0])

    # -- lifecycle -------------------------------------------------------------
    def begin(self, number: str) -> None:
        """Reserve the recipient and count the attempt against the rate limit."""
        self._in_flight.add(number)
        self._attempts.append(self.clock())

    def finish(self, number: str, *, start_cooldown: bool) -> None:
        self._in_flight.discard(number)
        if start_cooldown:
            self._last_attempt[number] = self.clock()
