"""End-to-end test of main.run_loop with fake camera / tracker / mouse.

Also proves that importing main has no side effects (it used to load the DLL,
call pyautogui and open Windows APIs at import time).
"""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

import main  # noqa: E402  (importing must not touch the OS)
from cursor_filter import PythonCursorEngine  # noqa: E402
from gesture_recognizer import GestureResult  # noqa: E402
from pointer_controller import PointerConfig, PointerController  # noqa: E402
from test_pointer_controller import FakeMouse, make_hand  # noqa: E402


class FakeCamera:
    def __init__(self, script):
        self.script = list(script)       # True = frame, False = no new frame

    def read_frame(self, timeout=0.1):
        ok = self.script.pop(0) if self.script else False
        return (True, np.zeros((480, 640, 3), dtype=np.uint8)) if ok else (False, None)


class ScriptedTracker:
    def __init__(self, hands_per_frame):
        self.script = list(hands_per_frame)
        self.drawn = 0

    def process(self, frame):
        return self.script.pop(0) if self.script else []

    def draw(self, frame, hands):
        self.drawn += 1


class ScriptedRecognizer:
    def __init__(self, results):
        self.results = list(results)
        self.resets = 0
        self.sizes = []

    def process(self, hand):
        return self.results.pop(0)

    def is_fist(self, hand):
        return False

    def reset(self):
        self.resets += 1

    def set_frame_size(self, w, h):
        self.sizes.append((w, h))


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1 / 30
        return self.t


class NoKeys:
    def poll(self):
        return []


def build(mouse=None):
    mouse = mouse or FakeMouse()
    engine = PythonCursorEngine(clock=lambda: 0.0)
    ctl = PointerController(mouse, engine, (1920, 1080), PointerConfig())
    return mouse, ctl


def test_importing_main_is_side_effect_free():
    assert callable(main.main) and callable(main.run_loop)


def test_importing_main_in_a_fresh_process_touches_no_os_api():
    """The old main loaded the DLL, called pyautogui and opened WinDLL at import."""
    root = Path(__file__).resolve().parents[1]
    code = (
        "import ctypes, sys\n"
        "calls = []\n"
        "if hasattr(ctypes, 'WinDLL'):\n"
        "    ctypes.WinDLL = lambda *a, **k: calls.append(a) or None\n"
        "sys.path.insert(0, 'python')\n"
        "import main\n"
        "assert not calls, calls\n"
        "assert 'pyautogui' not in sys.modules, 'pyautogui imported at import time'\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_full_session_move_click_drag_loss_and_stop_hotkey():
    move, none = GestureResult("MOVE"), GestureResult("NONE")
    mouse, ctl = build()

    open_hand = [make_hand((0.5, 0.5))]
    pinched = [make_hand((0.5, 0.5), pinch=0.1)]
    released = [make_hand((0.5, 0.5), pinch=0.9)]

    frames = (
        [open_hand] * 6 + [pinched] * 3 + [released]          # move, short pinch = click
        + [pinched] * 12 + [released]                         # long pinch = drag
        + [[]] * 15                                           # hand lost
    )
    results = [move] * 6 + [none] * 3 + [none] + [none] * 12 + [none]
    camera = FakeCamera([True] * len(frames))
    tracker = ScriptedTracker(frames)
    recognizer = ScriptedRecognizer(results)
    shown = []

    class Stop:
        def __init__(self, after):
            self.n = 0
            self.after = after

        def poll(self):
            self.n += 1
            return ["stop"] if self.n > self.after else []

    main.run_loop(
        camera, tracker, recognizer, ctl, Stop(len(frames)),
        show=lambda f: shown.append(f is not None) or False,
        clock=Clock(), sleep=lambda s: None,
    )

    kinds = [e[0] for e in mouse.events]
    assert kinds.count("click") == 1
    assert kinds.count("down") == 1 and kinds.count("up") == 1
    assert kinds.index("down") < kinds.index("up")
    assert recognizer.sizes == [(640, 480)]
    assert recognizer.resets == 1                            # once, when tracking was lost
    assert tracker.drawn > 0 and any(shown)
    assert not ctl.dragging


def test_camera_dropouts_keep_the_loop_alive_and_release_a_drag():
    none = GestureResult("NONE")
    mouse, ctl = build()
    frames = [[make_hand((0.5, 0.5))]] * 4 + [[make_hand((0.5, 0.5), pinch=0.1)]] * 12
    results = [GestureResult("MOVE")] * 4 + [none] * 12
    camera = FakeCamera([True] * len(frames) + [False] * 20)   # camera then stops
    shown = []

    main.run_loop(
        camera, ScriptedTracker(frames), ScriptedRecognizer(results), ctl, NoKeys(),
        show=lambda f: shown.append(f) or False,
        clock=Clock(), sleep=lambda s: None, max_frames=len(frames) + 20,
    )

    assert [e[0] for e in mouse.events].count("up") == 1      # grace expired -> released
    assert any(f is None for f in shown)                                       # window kept responsive
    assert not ctl.dragging


def test_pause_hotkey_stops_pointer_actions_but_not_the_loop():
    mouse, ctl = build()

    class PauseThenStop:
        def __init__(self):
            self.calls = 0

        def poll(self):
            self.calls += 1
            return {1: ["pause"], 8: ["stop"]}.get(self.calls, [])

    frames = [[make_hand((0.5, 0.5))]] * 20
    main.run_loop(
        FakeCamera([True] * 20), ScriptedTracker(frames),
        ScriptedRecognizer([GestureResult("MOVE")] * 20), ctl, PauseThenStop(),
        show=lambda f: False, clock=Clock(), sleep=lambda s: None,
    )
    assert ctl.paused and not mouse.kinds("move")


def test_low_confidence_hand_is_ignored():
    assert main.usable_hand([make_hand(score=0.3)], 0.6) is None
    assert main.usable_hand([make_hand(score=0.3), make_hand(score=0.8)], 0.6).score == 0.8
    assert main.usable_hand([], 0.6) is None


def test_overlay_toggle_latency_and_engine_are_wired(monkeypatch):
    drawn = []
    monkeypatch.setattr(
        main, "draw_overlay", lambda frame, state: drawn.append(state.visible) or frame
    )
    mouse, ctl = build()
    state = main.DiagnosticsState()
    calls = {"n": 0}

    def show(frame):
        calls["n"] += 1
        return "overlay" if calls["n"] == 1 else False

    main.run_loop(
        FakeCamera([True] * 6),
        ScriptedTracker([[make_hand((0.5, 0.5))]] * 6),
        ScriptedRecognizer([GestureResult("MOVE")] * 6),
        ctl, NoKeys(), show=show, clock=Clock(), sleep=lambda s: None,
        max_frames=6, diagnostics=state,
    )

    assert state.visible is True                           # 'd' toggled it on
    assert drawn[0] is False and drawn[-1] is True         # drawn every frame
    assert len(state.latency) == 6                         # capture -> mouse event
    assert state.engine == "python"
    assert state.fps > 0 and state.stable_gesture == "MOVE"
    assert state.paused is False


def test_elevation_warning_is_polled_and_shown(monkeypatch):
    monkeypatch.setattr(main, "draw_overlay", lambda frame, state: frame)
    mouse, ctl = build()
    state = main.DiagnosticsState()
    checks = []

    def check():
        checks.append(1)
        return True

    main.run_loop(
        FakeCamera([True] * 6),
        ScriptedTracker([[make_hand((0.5, 0.5))]] * 6),
        ScriptedRecognizer([GestureResult("MOVE")] * 6),
        ctl, NoKeys(), show=lambda f: False, clock=Clock(), sleep=lambda s: None,
        max_frames=6, diagnostics=state, elevation_check=check,
    )

    assert state.warning == main.ELEVATED_TARGET_WARNING
    assert len(checks) == 1         # polled once, not once per frame


def test_elevation_warning_clears_when_the_target_is_no_longer_elevated(monkeypatch):
    monkeypatch.setattr(main, "draw_overlay", lambda frame, state: frame)
    mouse, ctl = build()
    state = main.DiagnosticsState()
    answers = iter([True, False, False, False])
    calls = []

    def check():
        calls.append(1)
        return next(answers, False)

    main.run_loop(
        FakeCamera([True] * 20),
        ScriptedTracker([[make_hand((0.5, 0.5))]] * 20),
        ScriptedRecognizer([GestureResult("MOVE")] * 20),
        ctl, NoKeys(), show=lambda f: False, clock=Clock(), sleep=lambda s: None,
        max_frames=20, diagnostics=state, elevation_check=check,
    )

    assert len(calls) >= 2
    assert state.warning is None


def test_unknown_mouse_backend_is_rejected_before_any_windows_call():
    with pytest.raises(SystemExit):
        main.main(["--backend", "trackpad"])


def test_latency_starts_when_the_camera_thread_captured_the_frame():
    """capture-to-mouse-event must start at capture, not at read_frame()."""
    mouse, ctl = build()
    state = main.DiagnosticsState()

    class StampedCamera(FakeCamera):
        last_capture_time = -0.25          # captured 250 ms before the fake clock

    main.run_loop(
        StampedCamera([True] * 2),
        ScriptedTracker([[make_hand((0.5, 0.5))]] * 2),
        ScriptedRecognizer([GestureResult("MOVE")] * 2),
        ctl, NoKeys(), show=lambda f: False, clock=Clock(), sleep=lambda s: None,
        max_frames=2, diagnostics=state,
    )

    assert state.latency.p50() >= 250      # measured from capture, not from the read


def test_gesture_thresholds_can_be_tuned_from_the_command_line():
    args = main.build_parser().parse_args([
        "--pinch-threshold", "0.42",
        "--release-threshold", "0.55",
        "--hold-threshold", "0.30",
        "--fist-override", "0.20",
    ])
    cfg = main.config_from_args(args)
    assert cfg.pinch_threshold == pytest.approx(0.42)
    assert cfg.release_threshold == pytest.approx(0.55)
    assert cfg.hold_threshold == pytest.approx(0.30)
    assert cfg.fist_override_ratio == pytest.approx(0.20)


def test_invalid_thresholds_are_rejected_before_any_windows_call():
    assert main.main(["--pinch-threshold", "0.50", "--release-threshold", "0.40"]) == 2


def test_run_loop_reports_fist_min_ratio_and_pinch_state(monkeypatch):
    monkeypatch.setattr(main, "draw_overlay", lambda frame, state: frame)
    mouse = FakeMouse()
    ctl = PointerController(
        mouse, PythonCursorEngine(clock=lambda: 0.0), (1920, 1080),
        PointerConfig(fist_override_ratio=0.18),
    )
    state = main.DiagnosticsState()

    class FistRecognizer(ScriptedRecognizer):
        def is_fist(self, hand):
            return True

    main.run_loop(
        FakeCamera([True] * 3),
        ScriptedTracker([[make_hand((0.5, 0.5), pinch=0.10)]] * 3),
        FistRecognizer([GestureResult("NONE")] * 3),
        ctl, NoKeys(), show=lambda f: False, clock=Clock(), sleep=lambda s: None,
        max_frames=3, diagnostics=state,
    )

    assert state.fist is True
    assert ctl.pinching is True                          # tight pinch wins over the fist
    assert state.min_ratio == pytest.approx(0.10)
    assert state.pinch_state == "pinching"
