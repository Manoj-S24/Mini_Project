"""On-screen diagnostics: latency statistics and a pure overlay renderer.

The overlay is what you turn on with the `d` key while the camera window is
focused. It answers the questions that matter when the pointer feels wrong:
which raw gesture the recogniser saw versus the debounced one, how tight the
pinch was, the camera frame rate, how long a frame took from capture to the
mouse event (median and 95th percentile over the last 120 frames), which
cursor engine is active, and whether the pointer is paused.

`draw_overlay` is pure: it draws on the frame it is given, returns that same
frame, and reads nothing outside its arguments. That lets the tests call it on
a blank numpy array without a camera or a window.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2

LATENCY_WINDOW = 120

FONT = cv2.FONT_HERSHEY_SIMPLEX
OVERLAY_LEFT = 10
OVERLAY_TOP = 232          # below the gesture/cursor lines drawn by main.py
LINE_HEIGHT = 24
COLOR_NORMAL = (0, 255, 0)
COLOR_WARNING = (0, 0, 255)
COLOR_TITLE = (0, 255, 255)


def percentile(values, q: float) -> float:
    """Nearest-rank percentile (q in 0..100) of an unsorted sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if q <= 0:
        return float(ordered[0])
    if q >= 100:
        return float(ordered[-1])
    rank = math.ceil(q / 100.0 * len(ordered)) - 1
    return float(ordered[max(0, min(rank, len(ordered) - 1))])


class LatencyWindow:
    """Capture-to-mouse-event latency of the last LATENCY_WINDOW frames."""

    def __init__(self, maxlen: int = LATENCY_WINDOW):
        self._values: deque[float] = deque(maxlen=maxlen)

    def add(self, milliseconds: float) -> None:
        if math.isfinite(milliseconds) and milliseconds >= 0.0:
            self._values.append(float(milliseconds))

    def values(self) -> list[float]:
        return list(self._values)

    def p50(self) -> float:
        return percentile(self._values, 50)

    def p95(self) -> float:
        return percentile(self._values, 95)

    def __len__(self) -> int:
        return len(self._values)


@dataclass
class DiagnosticsState:
    """Everything the overlay shows. Filled by main.run_loop each frame."""

    visible: bool = False
    raw_gesture: str = "NONE"
    stable_gesture: str = "NONE"
    pinch_ratio: float | None = None
    min_ratio: float | None = None
    pinch_state: str = "idle"
    fist: bool = False
    fps: float = 0.0
    engine: str = "python"
    paused: bool = False
    warning: str | None = None
    latency: LatencyWindow = field(default_factory=LatencyWindow)


def _lines(state: DiagnosticsState) -> list[tuple[str, tuple[int, int, int]]]:
    ratio = "--" if state.pinch_ratio is None else f"{state.pinch_ratio:.2f}"
    minimum = "--" if state.min_ratio is None else f"{state.min_ratio:.2f}"
    fist = "yes" if state.fist else "no"
    lines = [
        ("DIAGNOSTICS  (d to hide)", COLOR_TITLE),
        (f"gesture raw={state.raw_gesture} stable={state.stable_gesture}", COLOR_NORMAL),
        (
            f"pinch ratio={ratio} min={minimum} state={state.pinch_state} fist={fist}",
            COLOR_NORMAL,
        ),
        (f"fps={state.fps:.1f}", COLOR_NORMAL),
        (
            f"latency p50={state.latency.p50():.1f}ms "
            f"p95={state.latency.p95():.1f}ms n={len(state.latency)}",
            COLOR_NORMAL,
        ),
        (f"engine={state.engine}", COLOR_NORMAL),
        (f"paused={'yes' if state.paused else 'no'}", COLOR_NORMAL),
    ]
    if state.warning:
        lines.append((state.warning, COLOR_WARNING))
    return lines


def draw_overlay(frame, state: DiagnosticsState):
    """Draw the diagnostics panel on `frame`; returns the same frame.

    Pure apart from the frame it mutates: hidden state draws nothing, and no
    module or global state is read.
    """
    if not state.visible:
        return frame

    y = OVERLAY_TOP
    for text, color in _lines(state):
        cv2.putText(frame, text, (OVERLAY_LEFT, y), FONT, 0.55, color, 1, cv2.LINE_AA)
        y += LINE_HEIGHT
    return frame
