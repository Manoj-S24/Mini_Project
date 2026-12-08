"""Regression tests for truthful left-hand shortcut execution feedback."""

import csv
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = PROJECT_ROOT / "python"
sys.path.insert(0, str(PYTHON_DIR))

# The trace only needs the ordered finger names. The real module is used when
# running inside the complete project; this fallback keeps this test isolated.
try:
    import shortcut_finger_detector  # noqa: F401
except ImportError:  # pragma: no cover - used only by the reduced verification copy
    finger_module = ModuleType("shortcut_finger_detector")
    finger_module.FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")

    @dataclass(frozen=True)
    class FingerObservation:
        states: tuple
        confidence: tuple
        reasons: tuple = ("",) * 5
        measures: tuple = (None,) * 5

        @property
        def uncertain_fingers(self):
            return tuple(
                name for name, state, score in zip(
                    finger_module.FINGER_NAMES, self.states, self.confidence
                ) if state is None or score < 0.35
            )

        @property
        def pose(self):
            if self.uncertain_fingers:
                return None
            return tuple(bool(state) for state in self.states)

        @property
        def pattern(self):
            pose = self.pose
            return None if pose is None else "".join("1" if bit else "0" for bit in pose)

        def describe_uncertainty(self):
            return ", ".join(self.uncertain_fingers)

    class ShortcutFingerDetector:
        def observe(self, hand):
            raise NotImplementedError("The reduced test copy injects a detector fake")

        def reset(self):
            pass

        def set_frame_size(self, width, height):
            pass

    finger_module.FingerObservation = FingerObservation
    finger_module.ShortcutFingerDetector = ShortcutFingerDetector
    sys.modules["shortcut_finger_detector"] = finger_module

from shortcut_controller import ShortcutController, ShortcutExecutionResult  # noqa: E402
from shortcut_trace import COLUMNS, ShortcutTrace  # noqa: E402


class RecordingSender:
    def __init__(self):
        self.calls = []

    def send(self, keys):
        self.calls.append(tuple(keys))


class FakeWindowCycler:
    def __init__(self, *, minimize_result=True, maximize_result=123):
        self.minimize_result = minimize_result
        self.maximize_result = maximize_result
        self.observations = 0

    def observe_foreground(self):
        self.observations += 1

    def minimize_foreground(self):
        return self.minimize_result

    def maximize_next_minimized(self):
        return self.maximize_result


def test_keyboard_chord_reports_sent_not_verified_application_execution():
    sender = RecordingSender()
    result = ShortcutController(sender=sender).execute("FILE_EXPLORER")

    assert result == ShortcutExecutionResult(
        "SENT",
        "Keyboard shortcut input was accepted by the sender; "
        "target application handling is not verified",
    )
    assert len(sender.calls) == 1


def test_minimize_reports_no_target_when_no_eligible_foreground_window_exists():
    sender = RecordingSender()
    cycler = FakeWindowCycler(minimize_result=False)
    result = ShortcutController(sender=sender, window_cycler=cycler).execute(
        "MINIMIZE_ACTIVE"
    )

    assert result.outcome == "NO_TARGET"
    assert result.message == "No eligible foreground window to minimize"
    assert sender.calls == []


def test_minimize_reports_applied_only_after_window_cycler_confirms_it():
    cycler = FakeWindowCycler(minimize_result=True)
    result = ShortcutController(
        sender=RecordingSender(), window_cycler=cycler
    ).execute("MINIMIZE_ACTIVE")

    assert result.outcome == "APPLIED"
    assert result.message == "Active window minimized"


def test_maximize_reports_no_target_when_no_minimized_window_is_available():
    sender = RecordingSender()
    cycler = FakeWindowCycler(maximize_result=None)
    result = ShortcutController(sender=sender, window_cycler=cycler).execute(
        "MAXIMIZE_ACTIVE"
    )

    assert result.outcome == "NO_TARGET"
    assert result.message == "No minimized application window available"
    assert sender.calls == []


def test_maximize_reports_the_confirmed_window_handle():
    cycler = FakeWindowCycler(maximize_result=0x1234)
    result = ShortcutController(
        sender=RecordingSender(), window_cycler=cycler
    ).execute("MAXIMIZE_ACTIVE")

    assert result.outcome == "APPLIED"
    assert result.target == 0x1234


def test_shortcut_trace_appends_execution_result_and_timing(tmp_path):
    path = tmp_path / "shortcuts.csv"
    recognizer = SimpleNamespace(status="FIRED FILE_EXPLORER", armed=False,
                                 last_observation=None)
    result = ShortcutExecutionResult("APPLIED", "Active window minimized", 0x1234)
    trace = ShortcutTrace(str(path))
    trace.record(
        1.25, [], True, False, recognizer, "MINIMIZE_ACTIVE", result, "", 2.75
    )
    trace.close()

    with path.open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))

    assert list(row) == COLUMNS
    assert row["execution_outcome"] == "APPLIED"
    assert row["execution_message"] == "Active window minimized"
    assert row["execution_target"] == "0x1234"
    assert row["execution_error"] == ""
    assert row["execution_duration_ms"] == "2.750"
    assert row["frame_kind"] == "frame"
    assert row["recognizer_step"] == "process"


def test_shortcut_trace_preserves_old_columns_and_old_record_calls(tmp_path):
    original_columns = [
        "t", "hands_seen", "left_routed", "paused", "armed", "status",
        "command", "pattern", "uncertain",
    ] + [
        f"{finger}_{field}"
        for finger in ("thumb", "index", "middle", "ring", "pinky")
        for field in ("state", "conf", "reason", "angle", "ratio")
    ]
    assert COLUMNS[:len(original_columns)] == original_columns
    assert COLUMNS[len(original_columns):] == [
        "execution_outcome", "execution_message", "execution_target",
        "execution_error", "execution_duration_ms", "frame_kind", "recognizer_step",
    ]

    path = tmp_path / "legacy-call.csv"
    recognizer = SimpleNamespace(status="ARMED", armed=True, last_observation=None)
    trace = ShortcutTrace(str(path))
    trace.record(0.5, [], False, False, recognizer)
    trace.close()

    with path.open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    assert row["status"] == "ARMED"
    assert row["execution_outcome"] == ""
    assert row["execution_error"] == ""
    assert row["frame_kind"] == "frame"
    assert row["recognizer_step"] == "process"


def test_shortcut_trace_records_execution_errors_without_a_success_outcome(tmp_path):
    path = tmp_path / "failed.csv"
    recognizer = SimpleNamespace(status="FIRED TASK_VIEW", armed=False,
                                 last_observation=None)
    trace = ShortcutTrace(str(path))
    trace.record(2.0, [], True, False, recognizer, "TASK_VIEW", None,
                 "OSError: SendInput rejected the chord", 1.125)
    trace.close()

    with path.open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    assert row["execution_outcome"] == ""
    assert row["execution_error"] == "OSError: SendInput rejected the chord"
    assert row["execution_duration_ms"] == "1.125"


def _load_main_with_import_stubs(monkeypatch):
    """Load main.py without initializing cameras, trackers or Windows APIs."""
    def module(name, **attributes):
        value = ModuleType(name)
        for key, item in attributes.items():
            setattr(value, key, item)
        monkeypatch.setitem(sys.modules, name, value)
        return value

    class DiagnosticsState:
        def __init__(self):
            self.latency = SimpleNamespace(add=lambda value: None)
            self.warning = None
            self.visible = False

    module("camera", Camera=object)
    module("cursor_filter", load_engine=lambda: None)
    module("diagnostics", DiagnosticsState=DiagnosticsState,
           draw_overlay=lambda frame, state: frame)
    module("gesture_recognizer", GestureRecognizer=object)
    module("hand_tracker", HandTracker=object,
           hand_is_plausible=lambda hand: True,
           select_hand=lambda hands: hands[0] if hands else None)
    module("hand_routing", select_handed_hand=lambda hands, side, score:
           next((hand for hand in hands if hand.handedness == side), None))
    module("shortcut_recognizer", ShortcutRecognizer=object)
    module("shortcut_trace", ShortcutTrace=object)
    module("pointer_controller", PointerConfig=type("PointerConfig", (), {}),
           PointerController=object)
    module("trace_log", FrameTrace=object, TracingMouse=object)
    module("watchdog", Watchdog=object)
    module("win_input", Hotkeys=object, create_mouse=lambda *args: None,
           foreground_is_elevated=lambda: False)

    spec = importlib.util.spec_from_file_location(
        "main_shortcut_feedback_under_test", PYTHON_DIR / "main.py"
    )
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def test_main_result_text_does_not_overclaim_keyboard_action_success(monkeypatch):
    main = _load_main_with_import_stubs(monkeypatch)
    sent = ShortcutExecutionResult(
        "SENT", "Keyboard shortcut input was accepted by the sender"
    )
    applied = ShortcutExecutionResult("APPLIED", "Active window minimized")
    no_target = ShortcutExecutionResult(
        "NO_TARGET", "No minimized application window available"
    )

    sent_text = main.shortcut_result_text("FILE_EXPLORER", sent)
    applied_text = main.shortcut_result_text("MINIMIZE_ACTIVE", applied)
    no_target_text = main.shortcut_result_text("MAXIMIZE_ACTIVE", no_target)

    assert sent_text.startswith("SENT:") and "not verified" in sent_text
    assert applied_text == "APPLIED: Active window minimized"
    assert no_target_text.startswith("NO TARGET:")

    unconfirmed_text = main.shortcut_result_text("FILE_EXPLORER", None)
    assert unconfirmed_text.startswith("UNCONFIRMED:")
    assert "no verifiable result" in unconfirmed_text.lower()


def test_main_loop_displays_no_target_instead_of_the_recognizer_fired_status(monkeypatch):
    main = _load_main_with_import_stubs(monkeypatch)

    class FakeCamera:
        last_capture_time = 0

        def read_frame(self):
            return True, np.zeros((32, 32, 3), dtype=np.uint8)

    class FakeTracker:
        def process(self, frame):
            return [SimpleNamespace(handedness="Right", score=0.95),
                    SimpleNamespace(handedness="Left", score=0.95)]

        def draw(self, frame, hands):
            return None

    class FakePointerRecognizer:
        last_raw_gesture = "MOVE"

        def set_frame_size(self, width, height):
            pass

        def process(self, hand):
            return SimpleNamespace(gesture="MOVE")

        def is_fist(self, hand):
            return False

    class FakePointerController:
        cfg = SimpleNamespace(min_hand_score=0.0)
        paused = False
        dragging = False
        pinching = False
        last_pinch_ratio = None
        min_pinch_ratio = None
        watchdog_trips = 0
        release_pending = False
        input_safe_to_press = True
        mouse = None
        engine = None

        def update(self, *args):
            return SimpleNamespace(
                label="MOVE", tracking_lost=False, scroll_direction="NONE",
                cursor=None, tip=None,
            )

        def no_hand(self, now):
            return self.update()

    class FakeShortcutRecognizer:
        status = "FIRED MINIMIZE_ACTIVE - OPEN PALM TO REARM"

        def set_frame_size(self, width, height):
            pass

        def process(self, hand):
            return "MINIMIZE_ACTIVE"

        def reset(self):
            self.status = "TRACKING LOST"

    class FakeHotkeys:
        def poll(self):
            return []

    cycler = FakeWindowCycler(minimize_result=False)
    actual_shortcut_controller = ShortcutController(
        sender=RecordingSender(), window_cycler=cycler
    )
    drawn = []
    main.draw_text = lambda frame, text, *args: drawn.append(text)

    class TraceSink:
        def __init__(self):
            self.rows = []

        def record(self, *args):
            self.rows.append(args)

    trace_sink = TraceSink()
    main.run_loop(
        FakeCamera(), FakeTracker(), FakePointerRecognizer(), FakePointerController(),
        FakeHotkeys(), show=lambda frame: False, clock=lambda: 10.0,
        max_frames=1, shortcut_recognizer=FakeShortcutRecognizer(),
        shortcut_controller=actual_shortcut_controller, shortcut_trace=trace_sink,
    )

    left_line = next(line for line in drawn if line.startswith("Left shortcut:"))
    assert "NO TARGET" in left_line
    assert "FIRED MINIMIZE_ACTIVE" not in left_line
    assert len(trace_sink.rows) == 1
    assert trace_sink.rows[0][-2:] == ("frame", "process")


def test_main_loop_records_camera_gaps_for_offline_shortcut_replay(monkeypatch):
    main = _load_main_with_import_stubs(monkeypatch)

    class FakeCamera:
        def read_frame(self):
            return False, None

    class FakePointerRecognizer:
        def rebase_scroll(self):
            pass

        def reset(self):
            pass

    class FakePointerController:
        cfg = SimpleNamespace(min_hand_score=0.0)
        paused = False
        engine = None

        def no_hand(self, now):
            return SimpleNamespace(tracking_lost=False)

    class FakeShortcutRecognizer:
        status = "ARMED"

        def reset(self):
            self.status = "TRACKING LOST"

    class FakeShortcutController:
        release_pending = False

        def observe_foreground(self):
            pass

        def release_all(self):
            return True

    class TraceSink:
        def __init__(self):
            self.gaps = []

        def record_no_frame(self, *args, **kwargs):
            self.gaps.append((args, kwargs))

    class FakeHotkeys:
        def poll(self):
            return []

    sink = TraceSink()
    main.run_loop(
        FakeCamera(), FakePointerRecognizer(), FakePointerRecognizer(),
        FakePointerController(), FakeHotkeys(), show=lambda frame: False,
        clock=lambda: 5.0, sleep=lambda seconds: None, max_frames=1,
        shortcut_recognizer=FakeShortcutRecognizer(),
        shortcut_controller=FakeShortcutController(), shortcut_trace=sink,
    )

    assert len(sink.gaps) == 1
    assert sink.gaps[0][0][0] == 5.0
    assert sink.gaps[0][1]["reset_succeeded"] is True
