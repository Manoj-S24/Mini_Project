"""Independent, conservative finger detector for the left-hand shortcut path.

This module intentionally does not import or modify GestureRecognizer.  It uses
only the existing Hand.landmarks contract (21 normalized x/y/z landmarks).

The detector returns an UNCERTAIN state for borderline or contradictory
measurements.  Shortcut code must never turn UNCERTAIN into a guessed bit.
Thresholds are conservative starting values and still require webcam tuning.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional


FingerState = Optional[bool]  # True=extended, False=folded, None=uncertain
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
MIN_FINGER_CONFIDENCE = 0.35


@dataclass(frozen=True)
class FingerObservation:
    """One frame of five finger states and their geometry confidence."""

    states: tuple[FingerState, FingerState, FingerState, FingerState, FingerState]
    confidence: tuple[float, float, float, float, float]

    @property
    def is_certain(self) -> bool:
        return all(
            state is not None and score >= MIN_FINGER_CONFIDENCE
            for state, score in zip(self.states, self.confidence)
        )

    @property
    def pose(self) -> tuple[bool, bool, bool, bool, bool] | None:
        if not self.is_certain:
            return None
        return tuple(bool(state) for state in self.states)  # type: ignore[return-value]

    @property
    def pattern(self) -> str | None:
        pose = self.pose
        if pose is None:
            return None
        return "".join("1" if bit else "0" for bit in pose)


# MediaPipe hand landmark indices: (MCP, PIP, TIP) for each long finger.
_LONG_FINGERS = {
    "index": (5, 6, 8),
    "middle": (9, 10, 12),
    "ring": (13, 14, 16),
    "pinky": (17, 18, 20),
}


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _distance(a, b) -> float:
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def _angle(a, b, c) -> float:
    """Return angle ABC in degrees; 180 degrees is a straight finger."""
    ba = tuple(a[i] - b[i] for i in range(3))
    bc = tuple(c[i] - b[i] for i in range(3))
    mag_ba = math.sqrt(sum(value * value for value in ba))
    mag_bc = math.sqrt(sum(value * value for value in bc))
    if mag_ba <= 1e-9 or mag_bc <= 1e-9:
        return 0.0
    cosine = sum(ba[i] * bc[i] for i in range(3)) / (mag_ba * mag_bc)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


class ShortcutFingerDetector:
    """Classify fingers using independent landmark geometry and hysteresis.

    Long fingers use PIP angle plus fingertip reach relative to palm length.
    Thumb uses IP angle plus thumb-tip separation from the index MCP relative
    to palm width.  Borderline observations are returned as None.

    set_frame_size() should be called with the camera frame dimensions.  The
    z coordinate is scaled like x, following MediaPipe's normalized landmark
    convention.  No global/user calibration is stored.
    """

    def __init__(self) -> None:
        self._width = 1.0
        self._height = 1.0
        self._previous: dict[str, FingerState] = {name: None for name in FINGER_NAMES}

    def set_frame_size(self, width: int, height: int) -> None:
        if not isinstance(width, (int, float)) or not isinstance(height, (int, float)):
            raise ValueError("frame width and height must be numeric")
        if width <= 0 or height <= 0:
            raise ValueError("frame width and height must be positive")
        self._width = float(width)
        self._height = float(height)

    def reset(self) -> None:
        """Clear hysteresis after tracking loss or an ambiguous hand."""
        for name in FINGER_NAMES:
            self._previous[name] = None

    def _points(self, hand):
        landmarks = getattr(hand, "landmarks", None)
        if landmarks is None or len(landmarks) != 21:
            raise ValueError("shortcut detection requires exactly 21 hand landmarks")

        points = []
        for index, point in enumerate(landmarks):
            if len(point) != 3:
                raise ValueError(f"landmark {index} must contain x, y and z")
            x, y, z = (float(value) for value in point)
            if not all(math.isfinite(value) for value in (x, y, z)):
                raise ValueError(f"landmark {index} contains a non-finite coordinate")
            points.append((x * self._width, y * self._height, z * self._width))
        return points

    def _classify_long(self, name: str, angle: float, reach: float) -> tuple[FingerState, float]:
        previous = self._previous[name]

        if previous is True:
            if angle >= 147.0 and reach >= 0.62:
                state = True
            elif angle <= 124.0 or reach <= 0.46:
                state = False
            else:
                return None, 0.0
        elif previous is False:
            if angle >= 163.0 and reach >= 0.80:
                state = True
            elif angle <= 140.0 or reach <= 0.55:
                state = False
            else:
                return None, 0.0
        else:
            if angle >= 158.0 and reach >= 0.72:
                state = True
            elif angle <= 132.0 or reach <= 0.50:
                state = False
            else:
                return None, 0.0

        self._previous[name] = state
        if state:
            quality = min(_clamp01((angle - 145.0) / 35.0), _clamp01((reach - 0.58) / 0.35))
        else:
            angle_evidence = _clamp01((140.0 - angle) / 55.0)
            reach_evidence = _clamp01((0.64 - reach) / 0.32)
            quality = max(angle_evidence, reach_evidence)
        return state, quality

    def _classify_thumb(self, angle: float, spread: float) -> tuple[FingerState, float]:
        previous = self._previous["thumb"]

        if previous is True:
            if angle >= 140.0 and spread >= 0.62:
                state = True
            elif spread <= 0.40 or (angle <= 116.0 and spread <= 0.58):
                state = False
            else:
                return None, 0.0
        elif previous is False:
            if angle >= 158.0 and spread >= 0.78:
                state = True
            elif spread <= 0.52 or (angle <= 135.0 and spread <= 0.68):
                state = False
            else:
                return None, 0.0
        else:
            if angle >= 151.0 and spread >= 0.70:
                state = True
            elif spread <= 0.46 or (angle <= 126.0 and spread <= 0.64):
                state = False
            else:
                return None, 0.0

        self._previous["thumb"] = state
        if state:
            quality = min(_clamp01((angle - 135.0) / 40.0), _clamp01((spread - 0.56) / 0.38))
        else:
            spread_evidence = _clamp01((0.66 - spread) / 0.30)
            angle_evidence = _clamp01((132.0 - angle) / 45.0)
            quality = max(spread_evidence, angle_evidence)
        return state, quality

    def observe(self, hand) -> FingerObservation:
        """Return five confident bits or explicit uncertainty for this frame."""
        points = self._points(hand)
        palm_length = _distance(points[0], points[9])
        palm_width = _distance(points[5], points[17])
        if palm_length <= 1e-6 or palm_width <= 1e-6:
            raise ValueError("hand landmarks have degenerate palm geometry")

        # Thumb: IP joint angle plus abduction/reach from index MCP.
        thumb_angle = _angle(points[2], points[3], points[4])
        thumb_spread = _distance(points[4], points[5]) / palm_width
        thumb_state, thumb_quality = self._classify_thumb(thumb_angle, thumb_spread)

        states: list[FingerState] = [thumb_state]
        confidence: list[float] = [thumb_quality]
        for name, (mcp, pip, tip) in _LONG_FINGERS.items():
            angle = _angle(points[mcp], points[pip], points[tip])
            reach = _distance(points[mcp], points[tip]) / palm_length
            state, quality = self._classify_long(name, angle, reach)
            states.append(state)
            confidence.append(quality)

        return FingerObservation(tuple(states), tuple(confidence))  # type: ignore[arg-type]
