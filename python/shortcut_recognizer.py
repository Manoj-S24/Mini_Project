"""Independent left-hand pose recognizer for Windows shortcut commands.

Pose order is (thumb, index, middle, ring, pinky); True means extended.
The right-hand pointer recognizer is deliberately not shared with this class.
"""

from __future__ import annotations

from gesture_recognizer import GestureRecognizer


NEUTRAL_POSE = (True, True, True, True, True)

# Only these exact poses can emit commands. They do not match the right-hand
# MOVE (?1000) or SCROLL_MODE (?1100) rules in gesture_recognizer.py.
POSE_TO_COMMAND = {
    (False, True, True, True, True): "TASK_VIEW",
    (False, True, True, True, False): "FILE_EXPLORER",
    (False, True, False, False, True): "SETTINGS",
    (True, False, False, False, True): "TASK_MANAGER",
    (False, True, True, False, True): "SNIPPING_TOOL",
    (False, True, False, True, False): "SHOW_DESKTOP",
}


class ShortcutRecognizer:
    """Debounced, one-shot recognition with a neutral-pose rearm gate.

    Startup and tracking recovery are disarmed. The user must first hold an
    open palm (all five fingers extended) for neutral_frames. A shortcut then
    needs activation_frames consecutive matching frames and can fire only once
    until the neutral pose is shown again.
    """

    def __init__(
        self,
        finger_detector=None,
        *,
        activation_frames: int = 5,
        neutral_frames: int = 3,
    ):
        if not isinstance(activation_frames, int) or activation_frames < 1:
            raise ValueError("activation_frames must be an integer >= 1")
        if not isinstance(neutral_frames, int) or neutral_frames < 1:
            raise ValueError("neutral_frames must be an integer >= 1")

        self._detector = finger_detector or GestureRecognizer()
        self.activation_frames = activation_frames
        self.neutral_frames = neutral_frames
        self._candidate = None
        self._count = 0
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

    def _observe(self, pose) -> int:
        if pose == self._candidate:
            self._count += 1
        else:
            self._candidate = pose
            self._count = 1
        return self._count

    def process(self, hand) -> str | None:
        """Return a command identifier once when a stable pose is recognized."""
        fingers = self._detector.detect_fingers(hand)
        pose = (
            bool(fingers.thumb),
            bool(fingers.index),
            bool(fingers.middle),
            bool(fingers.ring),
            bool(fingers.pinky),
        )
        count = self._observe(pose)

        if pose == NEUTRAL_POSE:
            if count >= self.neutral_frames:
                self._armed = True
                self._has_fired = False
                self.status = "ARMED"
            else:
                self.status = "HOLD OPEN PALM"
            return None

        if not self._armed:
            self.status = (
                "OPEN PALM TO REARM" if self._has_fired
                else "SHOW OPEN PALM TO ARM"
            )
            return None

        command = POSE_TO_COMMAND.get(pose)
        if command is None:
            self.status = "ARMED - UNKNOWN POSE"
            return None

        if count < self.activation_frames:
            self.status = f"HOLD {command}"
            return None

        # Disarm before returning: a held pose cannot repeatedly fire even if
        # the caller takes time to send the Windows keyboard input.
        self._armed = False
        self._has_fired = True
        self.status = f"FIRED {command} - OPEN PALM TO REARM"
        return command

    def reset(self) -> None:
        """Disarm after hand/camera loss; require a fresh neutral pose."""
        reset_detector = getattr(self._detector, "reset", None)
        if reset_detector is not None:
            reset_detector()
        self._candidate = None
        self._count = 0
        self._armed = False
        self._has_fired = False
        self.status = "TRACKING LOST - OPEN PALM TO ARM"
