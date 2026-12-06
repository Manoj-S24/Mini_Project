"""Integration-level check that main routes Left and Right into separate paths."""

from pathlib import Path
from types import ModuleType, SimpleNamespace
import importlib.util
import sys
import unittest

import numpy as np

PY_DIR = Path(__file__).resolve().parents[1] / "python"
sys.path.insert(0, str(PY_DIR))


def _stub_module(name, **attributes):
    module = ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


class _Latency:
    def add(self, value):
        self.last = value


class _DiagnosticsState:
    def __init__(self):
        self.latency = _Latency()
        self.warning = None
        self.visible = False


# Stub unrelated project collaborators so this test exercises the exact uploaded
# main.py routing logic without creating a camera, mouse, MediaPipe model or OS input.
_STUB_NAMES = (
    "camera", "cursor_filter", "diagnostics", "hand_tracker",
    "pointer_controller", "trace_log", "watchdog", "win_input",
)
_MISSING = object()
_previous_modules = {name: sys.modules.get(name, _MISSING) for name in _STUB_NAMES}
try:
    _stub_module("camera", Camera=object)
    _stub_module("cursor_filter", load_engine=lambda: None)
    _stub_module("diagnostics", DiagnosticsState=_DiagnosticsState, draw_overlay=lambda frame, diag: None)
    _stub_module("hand_tracker", HandTracker=object, hand_is_plausible=lambda hand: True,
                 select_hand=lambda hands: max(hands, key=lambda hand: hand.score) if hands else None)
    _stub_module("pointer_controller", PointerConfig=type("PointerConfig", (), {}), PointerController=object)
    _stub_module("trace_log", FrameTrace=object, TracingMouse=object)
    _stub_module("watchdog", Watchdog=object)
    _stub_module("win_input", Hotkeys=object, create_mouse=lambda *args: None,
                 foreground_is_elevated=lambda: False)

    _spec = importlib.util.spec_from_file_location("main_dual_hand_under_test", PY_DIR / "main.py")
    main = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = main
    _spec.loader.exec_module(main)
finally:
    for _name, _previous in _previous_modules.items():
        if _previous is _MISSING:
            sys.modules.pop(_name, None)
        else:
            sys.modules[_name] = _previous
    sys.modules.pop("main_dual_hand_under_test", None)


class _Hand:
    def __init__(self, label, score=0.95):
        self.handedness = label
        self.score = score


class _Camera:
    last_capture_time = 10.0

    def read_frame(self):
        return True, np.zeros((240, 320, 3), dtype=np.uint8)


class _Tracker:
    def __init__(self, hands):
        self.hands = hands

    def process(self, frame):
        return self.hands

    def draw(self, frame, hands):
        return frame


class _RightRecognizer:
    def __init__(self):
        self.processed = []
        self.last_raw_gesture = "MOVE"

    def set_frame_size(self, width, height):
        self.frame_size = (width, height)

    def process(self, hand):
        self.processed.append(hand)
        return SimpleNamespace(gesture="MOVE")

    def is_fist(self, hand):
        return False

    def reset(self):
        self.reset_called = True

    def rebase_scroll(self):
        pass


class _RightController:
    def __init__(self):
        self.cfg = SimpleNamespace(min_hand_score=0.0)
        self.engine = SimpleNamespace(name="fake")
        self.mouse = SimpleNamespace(failures=0)
        self.watchdog_trips = 0
        self.release_pending = False
        self.input_safe_to_press = True
        self.paused = False
        self.dragging = False
        self.pinching = False
        self.updated = []
        self.no_hand_calls = 0

    def update(self, hand, result, is_fist, frame_w, frame_h, now, dt):
        self.updated.append((hand, result.gesture))
        return SimpleNamespace(
            label="MOVE", tracking_lost=False, scroll_direction="NONE",
            cursor=None, tip=None,
        )

    def no_hand(self, now):
        self.no_hand_calls += 1
        return SimpleNamespace(
            label="NO HAND", tracking_lost=False, scroll_direction="NONE",
            cursor=None, tip=None,
        )

    def toggle_pause(self):
        self.paused = not self.paused


class _Hotkeys:
    def poll(self):
        return []


class _ShortcutRecognizer:
    def __init__(self):
        self.processed = []
        self.status = "ARMED"
        self.reset_calls = 0

    def set_frame_size(self, width, height):
        self.frame_size = (width, height)

    def process(self, hand):
        self.processed.append(hand)
        return "FILE_EXPLORER"

    def reset(self):
        self.reset_calls += 1


class _ShortcutController:
    def __init__(self):
        self.commands = []

    def execute(self, command):
        self.commands.append(command)


class MainDualHandRoutingTests(unittest.TestCase):
    def _run_one_frame(self, hands):
        camera = _Camera()
        tracker = _Tracker(hands)
        right_recognizer = _RightRecognizer()
        right_controller = _RightController()
        left_recognizer = _ShortcutRecognizer()
        left_controller = _ShortcutController()

        main.run_loop(
            camera, tracker, right_recognizer, right_controller,
            _Hotkeys(), lambda frame: True,
            clock=lambda: 10.033,
            shortcut_recognizer=left_recognizer,
            shortcut_controller=left_controller,
        )
        return right_recognizer, right_controller, left_recognizer, left_controller

    def test_both_hands_route_correctly_even_when_detection_order_reverses(self):
        left = _Hand("Left")
        right = _Hand("Right")
        for ordering in ((left, right), (right, left)):
            right_rec, right_ctrl, left_rec, left_ctrl = self._run_one_frame(ordering)
            self.assertEqual(right_rec.processed, [right])
            self.assertEqual(right_ctrl.updated, [(right, "MOVE")])
            self.assertEqual(left_rec.processed, [left])
            self.assertEqual(left_ctrl.commands, ["FILE_EXPLORER"])

    def test_left_hand_only_never_enters_mouse_recognizer_or_controller_update(self):
        left = _Hand("Left")
        right_rec, right_ctrl, left_rec, left_ctrl = self._run_one_frame([left])
        self.assertEqual(right_rec.processed, [])
        self.assertEqual(right_ctrl.updated, [])
        self.assertEqual(right_ctrl.no_hand_calls, 1)
        self.assertEqual(left_rec.processed, [left])
        self.assertEqual(left_ctrl.commands, ["FILE_EXPLORER"])

    def test_low_confidence_left_hand_does_not_execute_shortcut(self):
        left = _Hand("Left", score=0.59)
        right_rec, right_ctrl, left_rec, left_ctrl = self._run_one_frame([left])
        self.assertEqual(right_rec.processed, [])
        self.assertEqual(right_ctrl.no_hand_calls, 1)
        self.assertEqual(left_rec.processed, [])
        self.assertEqual(left_ctrl.commands, [])
        self.assertGreater(left_rec.reset_calls, 0)


if __name__ == "__main__":
    unittest.main()
