"""Per-frame trace of everything that decides a click, written as a CSV file.

    python python/main.py --trace trace.csv

When a click "does not work" the cause is one of a handful of silent gates
(the pinch never got tight enough, the hand looked like a fist, the other
pinch won, scroll mode took over, the hand was lost). The camera window shows
only some of them, and only for the frame you happen to be looking at. This
file records all of them for every frame, together with every mouse button
event, the cursor position at the moment it was sent and what the backend
answered, so a failed click can be replayed afterwards and the exact gate named.

What the columns mean (and do not mean):
  * events lists the calls the program MADE; results is the backend's answer to
    each, in the same order: ok (it said True / inserted every event),
    REFUSED (False: Windows did not insert it), unknown (None: the backend does
    not say, which is always the case for the default pyautogui backend), or
    ERR:<exception>. "unknown" is not "accepted".
  * handedness_score is MediaPipe's confidence in "left" versus "right". It is
    not a measure of how good the landmarks are.
  * raw is the recogniser's single-frame gesture, stable the debounced one the
    controller acts on, label what the controller reported for the frame.
  * kind is "frame" for a camera frame and "no_frame" for a loop pass that had
    no new frame (the controller's lost-hand timer still runs then).
  * t is when the frame was received, before the hand model ran; proc_ms is how
    long the model and the controller took for it.
  * held lists buttons whose release the adapter has not confirmed.

Nothing here changes behaviour: TracingMouse forwards every call unchanged.
"""

from __future__ import annotations

import csv
import json

COLUMNS = (
    "t",                # seconds since the first traced pass
    "kind",             # frame | no_frame
    "hand",             # 1 = a trusted hand was seen this frame
    "handedness_score", # MediaPipe's left/right confidence for that hand
    "raw",              # recogniser gesture before debouncing
    "stable",           # recogniser gesture after debouncing (what the controller uses)
    "label",            # what the controller reported (MOVE, PINCHING, ...)
    "fist",             # 1 = the hand looked like a closed fist
    "left_ratio",       # thumb-index distance / knuckle width
    "right_ratio",      # thumb-middle distance / knuckle width
    "left_pinching",
    "dragging",
    "right_pinching",
    "wait_open_left",   # after a tracking loss: must open before a pinch counts
    "wait_open_right",
    "release_pending",  # 1 = a refused button release is being retried
    "held",             # buttons the adapter has not been able to release
    "cursor_x",         # cursor position after this frame
    "cursor_y",
    "moves",            # cursor moves sent this frame
    "events",           # button/wheel calls made this frame, with their position
    "results",          # the backend's answer to each of them
    "proc_ms",          # time spent on this pass
)

RESULT_OK = "ok"
RESULT_REFUSED = "REFUSED"
RESULT_UNKNOWN = "unknown"


def _result_name(value) -> str:
    if value is False:
        return RESULT_REFUSED
    if value is None:
        return RESULT_UNKNOWN
    return RESULT_OK


class TracingMouse:
    """Wraps a mouse backend, forwarding every call and noting button events.

    Each button or wheel event is recorded with the cursor position at the
    instant it is sent, which is where the operating system will deliver it,
    together with the backend's answer.
    """

    def __init__(self, mouse):
        self._mouse = mouse
        self._events: list[str] = []
        self._results: list[str] = []
        self._moves = 0
        self.last_results: list[str] = []

    def _where(self) -> str:
        try:
            x, y = self._mouse.position()
            return f"{int(x)},{int(y)}"
        except Exception:
            return "?"

    def _call(self, name, method, *args, **kwargs):
        where = self._where()
        try:
            answer = method(*args, **kwargs)
        except Exception as error:
            self._events.append(f"{name}@{where}")
            self._results.append(f"ERR:{type(error).__name__}")
            raise
        self._events.append(f"{name}@{where}")
        self._results.append(_result_name(answer))
        return answer

    def take(self) -> tuple[int, list[str]]:
        """Moves and events since the last call; clears them.

        The backend's answers to those events are left in last_results.
        """
        moves, events = self._moves, self._events
        self.last_results = self._results
        self._moves, self._events, self._results = 0, [], []
        return moves, events

    @property
    def failures(self):
        """Rejected-input count of the wrapped backend (0 if it has none)."""
        return getattr(self._mouse, "failures", 0)

    @property
    def acknowledges_input(self):
        """What the wrapped backend declares (None when it does not say)."""
        return getattr(self._mouse, "acknowledges_input", None)

    def buttons_held(self):
        """The wrapped adapter's unresolved buttons (empty when it has none)."""
        held = getattr(self._mouse, "buttons_held", None)
        return held() if held is not None else set()

    def release_buttons(self):
        """Forward the adapter's release retry (True when it has none)."""
        release = getattr(self._mouse, "release_buttons", None)
        return release() if release is not None else True

    def size(self):
        return self._mouse.size()

    def position(self):
        return self._mouse.position()

    def move(self, x, y):
        self._moves += 1
        return self._mouse.move(x, y)

    def down(self):
        return self._call("down", self._mouse.down)

    def up(self):
        return self._call("up", self._mouse.up)

    def click(self):
        return self._call("click", self._mouse.click)

    def right_click(self):
        return self._call("right_click", self._mouse.right_click)

    def scroll(self, *args, **kwargs):
        return self._call("scroll", self._mouse.scroll, *args, **kwargs)

    def hscroll(self, *args, **kwargs):
        return self._call("hscroll", self._mouse.hscroll, *args, **kwargs)


def _number(value) -> str:
    return "" if value is None else f"{value:.3f}"


class FrameTrace:
    """Writes one CSV row per loop pass (flushed, so a crash keeps it).

    meta -- optional dict (backend, configuration, ...) written next to the CSV
            as <path>.meta.json, so a trace says which backend produced it.
    """

    def __init__(self, path, mouse: TracingMouse, meta=None):
        self._mouse = mouse
        self._start = None
        self._file = open(path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(COLUMNS)
        self._file.flush()
        if meta is not None:
            document = dict(meta)
            document["columns"] = list(COLUMNS)
            try:
                with open(f"{path}.meta.json", "w", encoding="utf-8") as handle:
                    json.dump(document, handle, indent=2, default=str)
            except BaseException:
                self._file.close()          # do not leave the CSV open
                raise

    def record(self, now, hand, status, diag, controller, *,
               stable="", proc_ms=None, kind="frame") -> None:
        if self._file.closed:
            return
        if self._start is None:
            self._start = now

        moves, events = self._mouse.take()
        results = getattr(self._mouse, "last_results", [])
        try:
            cursor_x, cursor_y = self._mouse.position()
        except Exception:
            cursor_x = cursor_y = ""

        seen = hand is not None
        frame = kind == "frame"
        try:
            held = ";".join(sorted(self._mouse.buttons_held()))
        except Exception:
            held = ""

        self._writer.writerow([
            f"{now - self._start:.3f}",
            kind,
            int(seen),
            f"{hand.score:.2f}" if seen else "",
            diag.raw_gesture if frame else "",
            stable if frame else "",
            status.label,
            int(bool(diag.fist)) if frame else "",
            _number(getattr(controller, "last_pinch_ratio", None)) if seen else "",
            _number(getattr(controller, "last_right_ratio", None)) if seen else "",
            int(bool(getattr(controller, "pinching", False))),
            int(bool(getattr(controller, "dragging", False))),
            int(bool(getattr(controller, "right_pinching", False))),
            int(bool(getattr(controller, "_await_neutral", False))),
            int(bool(getattr(controller, "_right_await_neutral", False))),
            int(bool(getattr(controller, "release_pending", False))),
            held,
            cursor_x,
            cursor_y,
            moves,
            ";".join(events),
            ";".join(results),
            "" if proc_ms is None else f"{proc_ms:.1f}",
        ])
        self._file.flush()

    def record_no_frame(self, now, status, diag, controller, *, proc_ms=None) -> None:
        """A loop pass that had no new camera frame (hand-lost timer still ran)."""
        self.record(now, None, status, diag, controller, proc_ms=proc_ms, kind="no_frame")

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()
