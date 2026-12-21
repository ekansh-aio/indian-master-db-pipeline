"""
One shared throttle for every request the scraper sends to the eCourts portal.

  rate cap     all courts together stay under max_rps, however many workers run
  slow down    overload answers (408/429/5xx) and network errors halve the rate;
               successes win it back gradually
  Retry-After  honoured: nobody sends anything until the portal says so
  jitter       slots get a small random extra delay, so calls are not metronomic
  breaks       a short pause every BREAK_EVERY requests
  breaker      many failures in a row pause everyone, longer each time, and the
               run is abandoned (PortalAbort) if the portal does not recover
  refusal      a 403 means "go away": long pause, and abort if it keeps happening
"""

import logging
import random
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Optional

import requests

log = logging.getLogger("hc.scrape.pacer")

DEFAULT_MAX_RPS = 6.0
MIN_RPS         = 0.2
OVERLOAD        = (408, 429, 500, 502, 503, 504)
BREAKER_AFTER   = 8      # failures in a row
BREAKER_PAUSE   = 60     # seconds, doubled on every further trip
BREAKER_MAX     = 600
BREAKER_TRIPS   = 5      # trips without a single success before giving up
REFUSAL_PAUSE   = 300
REFUSAL_LIMIT   = 3
RETRY_AFTER_MAX = 900
CUT_INTERVAL    = 2.0    # one slow-down per burst of concurrent failures
JITTER          = 0.20   # add up to 20% of a slot, so calls are not perfectly regular
BREAK_EVERY     = 50     # short pause after this many requests
BREAK_SECONDS   = 5


class PortalAbort(RuntimeError):
    """The portal keeps failing or refusing us: stop the whole run."""


def _retry_after(response) -> float:
    value = (getattr(response, "headers", None) or {}).get("Retry-After")
    if not value:
        return 0.0
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = (parsedate_to_datetime(value)
                       - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError):
            return 0.0
    return max(0.0, min(seconds, RETRY_AFTER_MAX))


class Pacer:
    def __init__(self, max_rps: float = DEFAULT_MAX_RPS,
                 stop_event: Optional[threading.Event] = None,
                 clock=time.monotonic, jitter: float = JITTER,
                 break_every: int = BREAK_EVERY,
                 break_seconds: float = BREAK_SECONDS):
        self._lock  = threading.Lock()
        self._clock = clock
        self.jitter = jitter
        self.break_every = break_every
        self.break_seconds = break_seconds
        self.configure(max_rps, stop_event)

    def configure(self, max_rps: float,
                  stop_event: Optional[threading.Event] = None) -> None:
        """Reset all state. Called once at the start of a run."""
        if max_rps <= 0:
            raise ValueError("max_rps must be positive")
        with self._lock:
            self.max_rps     = max_rps
            self.rate        = max_rps
            self.stop        = stop_event or threading.Event()
            self.aborted     = ""
            self._next       = 0.0            # earliest start of the next request
            self._hold_until = 0.0            # nobody sends before this
            self._held_at    = float("-inf")  # when the current pause began
            self._last_cut   = float("-inf")
            self._failures   = 0
            self._trips      = 0
            self._refusals   = 0
            self._sent       = 0

    def send(self, fn, *args, **kwargs):
        """Wait for a turn, call fn(*args, **kwargs), and learn from the answer."""
        started = self._wait_turn()
        try:
            try:
                response = fn(*args, **kwargs)
            except requests.RequestException as e:
                self._failed(started, type(e).__name__)
                raise
            status = response.status_code
            if status == 403:
                self.refused(started, "HTTP 403")
            elif status in OVERLOAD:
                self._failed(started, f"HTTP {status}", _retry_after(response))
            else:
                with self._lock:
                    self._failures = self._trips = self._refusals = 0
                    self.rate = min(self.max_rps, self.rate + self.max_rps / 100)
            return response
        finally:
            self._break()

    def hold(self, seconds: float, why: str) -> None:
        """Pause every request for a while without counting it as a failure."""
        with self._lock:
            self._hold(self._clock(), seconds)
        log.info("  portal cooldown (%s): all requests paused for %.0fs",
                 why, seconds)

    def refused(self, started: Optional[float], why: str) -> None:
        """The portal is refusing us. started=None when not tied to a send()."""
        with self._lock:
            now = self._clock()
            if started is not None and started < self._held_at:
                return   # sent before the pause began: already accounted for
            self._refusals += 1
            self._slow_down()
            if self._refusals >= REFUSAL_LIMIT:
                self.aborted = f"portal refused us {self._refusals} times (last: {why})"
                return
            self._hold(now, REFUSAL_PAUSE)
            log.warning("  portal refused a request (%s): all requests paused for %ds",
                        why, REFUSAL_PAUSE)

    # ── internals ──────────────────────────────────────────────────────────────

    def _wait_turn(self) -> float:
        slot = None
        while True:
            with self._lock:
                if self.aborted:
                    raise PortalAbort(self.aborted)
                now = self._clock()
                # A pause that began after the slot was taken cancels the slot.
                if slot is None or slot < self._hold_until:
                    slot = max(now, self._next, self._hold_until)
                    self._next = slot + (1.0 / self.rate) * (
                        1.0 + random.random() * self.jitter)
            if self.stop.is_set():
                raise RuntimeError("shutting down")
            if slot <= now:
                return now
            self.stop.wait(min(slot - now, 1.0))

    def _break(self) -> None:
        """Give the portal a short rest after every break_every requests."""
        with self._lock:
            self._sent += 1
            if not self.break_every or self._sent % self.break_every:
                return
            # Not _hold(): a break is no answer to a failure, so failures of
            # requests already in flight still have to count.
            self._hold_until = max(self._hold_until,
                                   self._clock() + self.break_seconds)
            log.info("  short portal break: all requests paused for %.0fs",
                     self.break_seconds)

    def _slow_down(self) -> None:
        self.rate = max(min(MIN_RPS, self.max_rps), self.rate / 2)

    def _hold(self, now: float, seconds: float) -> None:
        self._held_at    = now
        self._hold_until = max(self._hold_until, now + seconds)

    def _failed(self, started: float, why: str, retry_after: float = 0.0) -> None:
        with self._lock:
            now = self._clock()
            if retry_after:
                self._hold_until = max(self._hold_until, now + retry_after)
                log.warning("  portal asked for a %.0fs pause (%s)", retry_after, why)
            if now - self._last_cut >= CUT_INTERVAL:
                self._last_cut = now
                self._slow_down()
                log.warning("  portal trouble (%s), slowing to %.2f requests/s",
                            why, self.rate)
            if started < self._held_at:
                return   # sent before the pause began: already accounted for
            self._failures += 1
            if self._failures < BREAKER_AFTER:
                return
            self._trips += 1
            if self._trips > BREAKER_TRIPS:
                self.aborted = (f"portal still failing after {BREAKER_TRIPS} pauses "
                                f"(last: {why})")
                return
            pause = min(BREAKER_MAX, BREAKER_PAUSE * 2 ** (self._trips - 1))
            self._failures = BREAKER_AFTER - 1   # one more failure trips again
            self._hold(now, pause)
            log.warning("  portal not answering (%s): all requests paused for %ds",
                        why, pause)


PACER = Pacer()
