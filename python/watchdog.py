"""Independent watchdog for a stalled pointer loop.

The main loop does everything on one thread: read a frame, run the hand model
(`detect_for_video` blocks until the frame is processed), update the pointer.
If any step stalls, nothing services the controller, so a drag started before
the stall keeps the mouse button held. trace.csv shows one such stall: 8.476 s
between two frames while a drag was active.

This thread watches how long ago the controller was last serviced and, when
that is longer than `stale_after` seconds while a button or a pinch is active,
asks the controller to release it (PointerController.watchdog_check). The
controller takes the same lock as the loop, so the watchdog can never release a
button in the middle of a press, and it never waits for the loop.

Limit: this is a Python thread. It runs whenever the stalled code lets other
Python threads run (blocking I/O, sleeps, most native calls). A native call
that keeps the interpreter lock for the whole stall would stall it too; whether
the hand model does that was not established.
"""

from __future__ import annotations

import threading


class Watchdog:
    """Polls controller.watchdog_check() every `interval` seconds."""

    def __init__(self, controller, stale_after: float = 1.0, interval: float = 0.1,
                 clock=None, log=print):
        self._controller = controller
        self._stale_after = stale_after
        self._interval = interval
        self._clock = clock          # None: the controller uses its own clock
        self._log = log
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._trips = 0

    @property
    def trips(self) -> int:
        """How many times it had to release input."""
        return self._trips

    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="PointerWatchdog", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop and wait for the thread. Safe to call more than once."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        if thread is None or not thread.is_alive():
            self._thread = None             # a thread that will not end stays visible

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                now = self._clock() if self._clock is not None else None
                if self._controller.watchdog_check(now=now, stale_after=self._stale_after):
                    self._trips += 1
                    if getattr(self._controller, "input_safe_to_press", True) is False:
                        outcome = "the release was refused and is being retried"
                    else:
                        outcome = "input released"
                    self._log(
                        f"Watchdog: no frame was processed for {self._stale_after:g} s "
                        f"while a button or pinch was active; {outcome}."
                    )
            except Exception as error:      # never let the watchdog itself die
                self._log(f"Watchdog error: {error}")
