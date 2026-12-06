"""Independent, fail-closed left-hand recognizer for Windows shortcuts.

Pose order is thumb, index, middle, ring, pinky. 1=extended, 0=folded.
The right-hand GestureRecognizer is never imported or modified here.
"""

from __future__ import annotations

import math
import time

from shortcut_finger_detector import FingerObservation, ShortcutFingerDetector


NEUTRAL_POSE = (True, True, True, True, True)

# User-selected patterns. These are exact five-bit tuples in finger order.
POSE_TO_COMMAND = {
    (False, True, True, True, True): "TASK_VIEW",          # 01111
    (False, True, False, False, False): "MINIMIZE_ACTIVE", # 01000
    (False, True, True, False, False): "MAXIMIZE_ACTIVE",  # 01100
    (False, True, True, True, False): "FILE_EXPLORER",     # 01110
    (True, True, False, False, False): "SNIPPING_TOOL",    # 11000
    (False, False, False, False, False): "LOCK_SCREEN",    # 00000
}
COMMAND_TO_POSE = {command: pose for pose, command in POSE_TO_COMMAND.items()}

DEFAULT_ACTIVATION_SECONDS = 0.36
DEFAULT_NEUTRAL_SECONDS = 0.28
TASK_VIEW_HOLD_SECONDS = 0.55  # differs from neutral only by thumb state
LOCK_SCREEN_HOLD_SECONDS = 1.0
DEFAULT_MINIMUM_FRAMES = 4
TASK_VIEW_MINIMUM_FRAMES = 6
DEFAULT_NEUTRAL_FRAMES = 3
LOCK_SCREEN_MINIMUM_FRAMES = 8
DEFAULT_MAX_FRAME_GAP_SECONDS = 0.50
# Consecutive uncertain frames tolerated before a pending candidate is dropped.
# Tolerated frames never count towards the hold and never fire a command.
DEFAULT_UNCERTAIN_TOLERANCE_FRAMES = 2


class ShortcutRecognizer:
    """Time-confirmed one-shot recognition with neutral-pose rearming.

    The default detector is independent from the existing right-hand
    GestureRecognizer. A custom detector implementing observe() or the legacy
    detect_fingers() API can be injected for deterministic tests.
    """

    def __init__(
        self,
        finger_detector=None,
        *,
        activation_seconds: float = DEFAULT_ACTIVATION_SECONDS,
        neutral_seconds: float = DEFAULT_NEUTRAL_SECONDS,
        minimum_frames: int = DEFAULT_MINIMUM_FRAMES,
        neutral_frames: int = DEFAULT_NEUTRAL_FRAMES,
        lock_screen_seconds: float = LOCK_SCREEN_HOLD_SECONDS,
        lock_screen_minimum_frames: int = LOCK_SCREEN_MINIMUM_FRAMES,
        max_frame_gap_seconds: float = DEFAULT_MAX_FRAME_GAP_SECONDS,
        uncertain_tolerance_frames: int = DEFAULT_UNCERTAIN_TOLERANCE_FRAMES,
        clock=time.monotonic,
    ) -> None:
        for name, value in (
            ("activation_seconds", activation_seconds),
            ("neutral_seconds", neutral_seconds),
            ("lock_screen_seconds", lock_screen_seconds),
            ("max_frame_gap_seconds", max_frame_gap_seconds),
        ):
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number")
        for name, value in (
            ("minimum_frames", minimum_frames),
            ("neutral_frames", neutral_frames),
            ("lock_screen_minimum_frames", lock_screen_minimum_frames),
        ):
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1")
        if not isinstance(uncertain_tolerance_frames, int) or uncertain_tolerance_frames < 0:
            raise ValueError("uncertain_tolerance_frames must be an integer >= 0")

        self._detector = finger_detector if finger_detector is not None else ShortcutFingerDetector()
        self.activation_seconds = float(activation_seconds)
        self.neutral_seconds = float(neutral_seconds)
        self.minimum_frames = minimum_frames
        self.neutral_frames = neutral_frames
        self.lock_screen_seconds = float(lock_screen_seconds)
        self.lock_screen_minimum_frames = lock_screen_minimum_frames
        self.max_frame_gap_seconds = float(max_frame_gap_seconds)
        self.uncertain_tolerance_frames = uncertain_tolerance_frames
        self._clock = clock
        self._uncertain_run = 0
        self.last_observation: FingerObservation | None = None

        self._candidate: tuple[bool, ...] | None = None
        self._candidate_count = 0
        self._candidate_since: float | None = None
        self._last_frame_at: float | None = None
        self._armed = False
        self._has_fired = False
        self.status = "SHOW OPEN PALM TO ARM"

    @property
    def armed(self) -> bool:
        return self._armed

    def set_frame_size(self, width: int, height: int) -> None:
        setter = getattr(self._detector, "set_frame_size", None)
        if setter is not None:
            setter(width, height)

    def _clear_candidate(self) -> None:
        self._candidate = None
        self._candidate_count = 0
        self._candidate_since = None
        self._uncertain_run = 0

    def _read_pose(self, hand) -> tuple[bool, ...] | None:
        observer = getattr(self._detector, "observe", None)
        if observer is not None:
            observation = observer(hand)
            if not isinstance(observation, FingerObservation):
                raise TypeError("detector.observe() must return FingerObservation")
            self.last_observation = observation
            return observation.pose

        # Compatibility for existing fake/test detectors implementing the old
        # detect_fingers() interface. Production uses ShortcutFingerDetector.
        detect = getattr(self._detector, "detect_fingers", None)
        if detect is None:
            raise TypeError("finger detector must implement observe() or detect_fingers()")
        self.last_observation = None
        fingers = detect(hand)
        values = tuple(getattr(fingers, name) for name in ("thumb", "index", "middle", "ring", "pinky"))
        if any(value is None for value in values):
            return None
        if any(not isinstance(value, bool) for value in values):
            raise TypeError("detect_fingers() values must be bool or None")
        return values

    def _observe(self, pose: tuple[bool, ...], now: float) -> int:
        if pose != self._candidate or self._candidate_since is None:
            self._candidate = pose
            self._candidate_count = 1
            self._candidate_since = now
        else:
            self._candidate_count += 1
        return self._candidate_count

    def process(self, hand, now: float | None = None) -> str | None:
        """Return a whitelisted command once after a stable, confident pose."""
        timestamp = self._clock() if now is None else float(now)
        if not math.isfinite(timestamp):
            raise ValueError("now must be finite")

        if self._last_frame_at is not None:
            gap = timestamp - self._last_frame_at
            if gap < 0:
                self._clear_candidate()
                self._detector.reset() if hasattr(self._detector, "reset") else None
            elif gap > self.max_frame_gap_seconds:
                self._clear_candidate()
        self._last_frame_at = timestamp

        pose = self._read_pose(hand)
        if pose is None:
            observation = self.last_observation
            detail = observation.describe_uncertainty() if observation is not None else ""
            suffix = f": {detail}" if detail else ""
            # Bounded tolerance: a short uncertain run keeps the pending
            # candidate (it is not counted and cannot fire); a longer run
            # clears it, as before.
            if self._candidate is not None and self._uncertain_run < self.uncertain_tolerance_frames:
                self._uncertain_run += 1
                self.status = f"HOLD STEADY{suffix}"
                return None
            self._clear_candidate()
            base = "UNCERTAIN - HOLD HAND STEADY" if self._armed else "SHOW CLEAR OPEN PALM TO ARM"
            self.status = base + suffix
            return None
        self._uncertain_run = 0

        count = self._observe(pose, timestamp)
        assert self._candidate_since is not None
        held_for = max(0.0, timestamp - self._candidate_since)

        if pose == NEUTRAL_POSE:
            if count >= self.neutral_frames and held_for >= self.neutral_seconds:
                self._armed = True
                self._has_fired = False
                self.status = "ARMED"
            else:
                self.status = "HOLD OPEN PALM TO ARM" if not self._has_fired else "OPEN PALM TO REARM"
            return None

        if not self._armed:
            self.status = "OPEN PALM TO REARM" if self._has_fired else "SHOW OPEN PALM TO ARM"
            return None

        command = POSE_TO_COMMAND.get(pose)
        if command is None:
            self.status = "ARMED - UNKNOWN POSE"
            return None

        if command == "LOCK_SCREEN":
            required_seconds = self.lock_screen_seconds
            required_frames = self.lock_screen_minimum_frames
        elif command == "TASK_VIEW":
            required_seconds = max(self.activation_seconds, TASK_VIEW_HOLD_SECONDS)
            required_frames = max(self.minimum_frames, TASK_VIEW_MINIMUM_FRAMES)
        else:
            required_seconds = self.activation_seconds
            required_frames = self.minimum_frames
        if count < required_frames or held_for < required_seconds:
            remaining = max(0.0, required_seconds - held_for)
            self.status = f"HOLD {command} {remaining:.1f}s"
            return None

        # Disarm before returning so a held pose cannot repeat the command.
        self._armed = False
        self._has_fired = True
        self.status = f"FIRED {command} - OPEN PALM TO REARM"
        return command

    def reset(self) -> None:
        """Disarm and clear all finger/temporal state after hand or camera loss."""
        reset_detector = getattr(self._detector, "reset", None)
        if reset_detector is not None:
            reset_detector()
        self._clear_candidate()
        self._last_frame_at = None
        self._armed = False
        self._has_fired = False
        self.status = "TRACKING LOST - OPEN PALM TO ARM"
