
"""Independent, conservative finger detector for the left-hand shortcut path.

This module intentionally does not import or modify GestureRecognizer. It uses
only the existing Hand.landmarks contract (21 normalized x/y/z landmarks).

Finger states use hysteresis. Confidence is calculated against the same
thresholds that accepted the state, so a valid hysteresis state is not
incorrectly rejected by a second, stricter confidence threshold.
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


def _margin_confidence(margin: float, scale: float) -> float:
    """Confidence starts at the accepted boundary and rises with margin."""
    if scale <= 0:
        raise ValueError("confidence scale must be positive")

    return MIN_FINGER_CONFIDENCE + (
        1.0 - MIN_FINGER_CONFIDENCE
    ) * _clamp01(margin / scale)


class ShortcutFingerDetector:
    """Classify fingers using independent landmark geometry and hysteresis.

    Long fingers use PIP angle plus fingertip reach relative to palm length.
    Thumb uses IP angle plus thumb-tip separation from the index MCP relative
    to palm width.

    Borderline observations remain uncertain. Confidence is consistent with
    the threshold branch that accepted each finger state.
    """

    def __init__(self) -> None:
        self._width = 1.0
        self._height = 1.0
        self._previous: dict[str, FingerState] = {
            name: None for name in FINGER_NAMES
        }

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
            raise ValueError(
                "shortcut detection requires exactly 21 hand landmarks"
            )

        points = []

        for index, point in enumerate(landmarks):
            if len(point) != 3:
                raise ValueError(
                    f"landmark {index} must contain x, y and z"
                )

            x, y, z = (float(value) for value in point)

            if not all(math.isfinite(value) for value in (x, y, z)):
                raise ValueError(
                    f"landmark {index} contains a non-finite coordinate"
                )

            points.append(
                (
                    x * self._width,
                    y * self._height,
                    z * self._width,
                )
            )

        return points

    def _classify_long(
        self,
        name: str,
        angle: float,
        reach: float,
    ) -> tuple[FingerState, float]:

        previous = self._previous[name]

        # Select the same thresholds used for state classification.
        if previous is True:
            extend_angle, extend_reach = 147.0, 0.62
            fold_angle, fold_reach = 124.0, 0.46

        elif previous is False:
            extend_angle, extend_reach = 163.0, 0.80
            fold_angle, fold_reach = 140.0, 0.55

        else:
            extend_angle, extend_reach = 158.0, 0.72
            fold_angle, fold_reach = 132.0, 0.50

        # Extended: both angle and reach must pass.
        if angle >= extend_angle and reach >= extend_reach:
            state = True

            angle_confidence = _margin_confidence(
                angle - extend_angle, 25.0
            )
            reach_confidence = _margin_confidence(
                reach - extend_reach, 0.25
            )

            confidence = min(
                angle_confidence,
                reach_confidence,
            )

        # Folded: either clear angle evidence or clear reach evidence.
        elif angle <= fold_angle or reach <= fold_reach:
            state = False

            angle_confidence = (
                _margin_confidence(fold_angle - angle, 30.0)
                if angle <= fold_angle
                else 0.0
            )

            reach_confidence = (
                _margin_confidence(fold_reach - reach, 0.25)
                if reach <= fold_reach
                else 0.0
            )

            confidence = max(
                angle_confidence,
                reach_confidence,
            )

        else:
            return None, 0.0

        self._previous[name] = state
        return state, confidence

    def _classify_thumb(
        self,
        angle: float,
        spread: float,
    ) -> tuple[FingerState, float]:

        previous = self._previous["thumb"]

        if previous is True:
            extend_angle, extend_spread = 140.0, 0.62
            fold_spread = 0.40
            fold_angle, combined_fold_spread = 116.0, 0.58

        elif previous is False:
            extend_angle, extend_spread = 158.0, 0.78
            fold_spread = 0.52
            fold_angle, combined_fold_spread = 135.0, 0.68

        else:
            extend_angle, extend_spread = 151.0, 0.70
            fold_spread = 0.46
            fold_angle, combined_fold_spread = 126.0, 0.64

        # Extended: both angle and spread must pass.
        if angle >= extend_angle and spread >= extend_spread:
            state = True

            angle_confidence = _margin_confidence(
                angle - extend_angle, 30.0
            )
            spread_confidence = _margin_confidence(
                spread - extend_spread, 0.30
            )

            confidence = min(
                angle_confidence,
                spread_confidence,
            )

        # Folded: either a close thumb spread or a combined angle/spread test.
        elif (
            spread <= fold_spread
            or (
                angle <= fold_angle
                and spread <= combined_fold_spread
            )
        ):
            state = False

            spread_confidence = (
                _margin_confidence(fold_spread - spread, 0.25)
                if spread <= fold_spread
                else 0.0
            )

            combined_confidence = 0.0

            if (
                angle <= fold_angle
                and spread <= combined_fold_spread
            ):
                angle_confidence = _margin_confidence(
                    fold_angle - angle, 30.0
                )
                combined_spread_confidence = _margin_confidence(
                    combined_fold_spread - spread, 0.25
                )

                combined_confidence = min(
                    angle_confidence,
                    combined_spread_confidence,
                )

            confidence = max(
                spread_confidence,
                combined_confidence,
            )

        else:
            return None, 0.0

        self._previous["thumb"] = state
        return state, confidence

    def observe(self, hand) -> FingerObservation:
        """Return five confident bits or explicit uncertainty for this frame."""
        points = self._points(hand)

        palm_length = _distance(points[0], points[9])
        palm_width = _distance(points[5], points[17])

        if palm_length <= 1e-6 or palm_width <= 1e-6:
            raise ValueError("hand landmarks have degenerate palm geometry")

        # Thumb: IP joint angle plus separation from index MCP.
        thumb_angle = _angle(points[2], points[3], points[4])
        thumb_spread = _distance(points[4], points[5]) / palm_width

        thumb_state, thumb_confidence = self._classify_thumb(
            thumb_angle,
            thumb_spread,
        )

        states: list[FingerState] = [thumb_state]
        confidence: list[float] = [thumb_confidence]

        for name, (mcp, pip, tip) in _LONG_FINGERS.items():
            angle = _angle(
                points[mcp],
                points[pip],
                points[tip],
            )

            reach = _distance(
                points[mcp],
                points[tip],
            ) / palm_length

            state, score = self._classify_long(
                name,
                angle,
                reach,
            )

            states.append(state)
            confidence.append(score)

        return FingerObservation(
            tuple(states),  # type: ignore[arg-type]
            tuple(confidence),  # type: ignore[arg-type]
        )
