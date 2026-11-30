"""Per-frame trace of everything that decides a click, written as a CSV file.

    python python/main.py --trace trace.csv

When a click "does not work" the cause is one of a handful of silent gates
(the pinch never got tight enough, the hand looked like a fist, the other
pinch won, scroll mode took over, the hand was lost). The camera window shows
only some of them, and only for the frame you happen to be looking at. This
file records all of them for every frame, together with every mouse button
event and the cursor position at the moment it was sent, so a failed click
can be replayed afterwards and the exact gate named.

Nothing here changes behaviour: TracingMouse forwards every call unchanged.
"""

from __future__ import annotations

import csv

COLUMNS = (
    "t",                # seconds since the first traced frame
    "hand",             # 1 = a trusted hand was seen this frame
    "score",            # tracker confidence of that hand
    "raw",              # recogniser gesture before debouncing
    "label",            # what the controller reported (MOVE, PINCHING, ...)
    "fist",             # 1 = the hand looked like a closed fist
    "left_ratio",       # thumb-index distance / knuckle width
    "right_ratio",      # thumb-middle distance / knuckle width
    "left_pinching",
    "dragging",
    "right_pinching",
    "wait_open_left",   # after a tracking loss: must open before a pinch counts
    "wait_open_right",
    "cursor_x",         # cursor position after this frame
    "cursor_y",
    "moves",            # cursor moves sent this frame
    "events",           # button/wheel events sent this frame, with their position
)


class TracingMouse:
    """Wraps a mouse backend, forwarding every call and noting button events.

    Each button or wheel event is recorded with the cursor position at the
    instant it is sent, which is where the operating system will deliver it.
    """

    def __init__(self, mouse):
        self._mouse = mouse
        self._events: list[str] = []
        self._moves = 0

    def _where(self) -> str:
        try:
            x, y = self._mouse.position()
            return f"{int(x)},{int(y)}"
        except Exception:
            return "?"

    def _note(self, name: str) -> None:
        self._events.append(f"{name}@{self._where()}")

    def take(self) -> tuple[int, list[str]]:
        """Moves and events since the last call; clears them."""
        moves, events = self._moves, self._events
        self._moves, self._events = 0, []
        return moves, events

    @property
    def failures(self):
        """Rejected-input count of the wrapped backend (0 if it has none)."""
        return getattr(self._mouse, "failures", 0)

    def size(self):
        return self._mouse.size()

    def position(self):
        return self._mouse.position()

    def move(self, x, y):
        self._moves += 1
        return self._mouse.move(x, y)

    def down(self):
        self._note("down")
        return self._mouse.down()

    def up(self):
        self._note("up")
        return self._mouse.up()

    def click(self):
        self._note("click")
        return self._mouse.click()

    def right_click(self):
        self._note("right_click")
        return self._mouse.right_click()

    def scroll(self, *args, **kwargs):
        self._note("scroll")
        return self._mouse.scroll(*args, **kwargs)

    def hscroll(self, *args, **kwargs):
        self._note("hscroll")
        return self._mouse.hscroll(*args, **kwargs)


def _number(value) -> str:
    return "" if value is None else f"{value:.3f}"


class FrameTrace:
    """Writes one CSV row per processed frame (flushed, so a crash keeps it)."""

    def __init__(self, path, mouse: TracingMouse):
        self._mouse = mouse
        self._start = None
        self._file = open(path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(COLUMNS)
        self._file.flush()

    def record(self, now, hand, status, diag, controller) -> None:
        if self._file.closed:
            return
        if self._start is None:
            self._start = now

        moves, events = self._mouse.take()
        try:
            cursor_x, cursor_y = self._mouse.position()
        except Exception:
            cursor_x = cursor_y = ""

        seen = hand is not None
        self._writer.writerow([
            f"{now - self._start:.3f}",
            int(seen),
            f"{hand.score:.2f}" if seen else "",
            diag.raw_gesture,
            status.label,
            int(bool(diag.fist)),
            _number(getattr(controller, "last_pinch_ratio", None)) if seen else "",
            _number(getattr(controller, "last_right_ratio", None)) if seen else "",
            int(bool(getattr(controller, "pinching", False))),
            int(bool(getattr(controller, "dragging", False))),
            int(bool(getattr(controller, "right_pinching", False))),
            int(bool(getattr(controller, "_await_neutral", False))),
            int(bool(getattr(controller, "_right_await_neutral", False))),
            cursor_x,
            cursor_y,
            moves,
            ";".join(events),
        ])
        self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()
