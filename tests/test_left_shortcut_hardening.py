"""Left-hand shortcut tests for the detector, recognizer and main-loop wiring.

Deterministic: no webcam, no real keyboard input, no Windows API. Every shortcut
sender is a fake. The main-loop tests reuse the stubbed `main` from
test_main_dual_hand_routing so they run the real run_loop() routing code.
"""

import ctypes
import itertools
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

pytest.importorskip("numpy")

from shortcut_controller import SHORTCUT_KEYS, ShortcutController  # noqa: E402
from shortcut_finger_detector import (  # noqa: E402
    FINGER_NAMES,
    FingerObservation,
    ShortcutFingerDetector,
)
from shortcut_recognizer import (  # noqa: E402
    NEUTRAL_POSE,
    POSE_TO_COMMAND,
    ShortcutRecognizer,
)
from test_main_dual_hand_routing import (  # noqa: E402
    _Camera,
    _Hand,
    _Hotkeys,
    _RightController,
    _RightRecognizer,
    main as dual_main,
)
from test_shortcut_finger_detector import synthetic_hand  # noqa: E402
from test_shortcuts import RecordingSender  # noqa: E402


class PoseDetector:
    """Returns the pose carried by the fake hand, with full confidence."""

    def observe(self, hand):
        pose = hand.pose
        if pose is None:
            return FingerObservation((None,) * 5, (0.0,) * 5)
        return FingerObservation(tuple(pose), (1.0,) * 5)

    def reset(self):
        pass


# ------------------------------------------------------- detector: pinky

def realistic_hand(pattern, pinky_ratio=0.82):
    """synthetic_hand with a pinky shortened like a real hand.

    pinky_ratio is the little-finger / middle-finger length ratio. 0.82 is the
    anthropometric mean (index 18.72, middle 19.33, ring 18.30, little 15.87;
    PMC3588620 table 2). The pinky MCP-to-tip reach is shortened by that
    factor; every other landmark is unchanged.
    """
    hand = synthetic_hand(pattern)
    points = [list(p) for p in hand.landmarks]
    base = points[17]
    for index in (18, 20):
        points[index][1] = base[1] - (base[1] - points[index][1]) * pinky_ratio
    return SimpleNamespace(landmarks=tuple(tuple(p) for p in points))


def settle(detector, hand, frames=4):
    observation = None
    for _ in range(frames):
        observation = detector.observe(hand)
    return observation


@pytest.mark.parametrize("pattern", ["11111", "01111", "01000", "01100", "01110", "11000", "00000"])
def test_a_realistically_short_pinky_still_gives_the_reference_poses(pattern):
    observation = settle(ShortcutFingerDetector(), realistic_hand(pattern))
    assert observation.pattern == pattern


def test_the_pinky_reach_scale_is_what_makes_a_short_pinky_extended():
    """Mutation check: with an unscaled 0.72 threshold this pinky is uncertain."""
    import shortcut_finger_detector as module
    hand = realistic_hand("11111", pinky_ratio=0.80)
    assert settle(ShortcutFingerDetector(), hand).states[4] is True
    saved = dict(module._REACH_SCALE)
    try:
        module._REACH_SCALE["pinky"] = 1.0
        # reach of this pinky: 0.30 * 0.80 / palm length 0.35 = 0.69 < 0.72
        assert settle(ShortcutFingerDetector(), hand).states[4] is None
    finally:
        module._REACH_SCALE.update(saved)


def test_a_half_curled_pinky_is_still_uncertain_not_guessed():
    detector = ShortcutFingerDetector()
    hand = realistic_hand("11111")
    points = [list(p) for p in hand.landmarks]
    points[20] = [points[17][0] + 0.03, points[17][1] - 0.20, 0.0]   # long enough angle, short reach
    observation = settle(detector, SimpleNamespace(landmarks=tuple(tuple(p) for p in points)), 1)
    assert observation.states[4] is None
    assert "pinky" in observation.uncertain_fingers


def test_the_observation_names_the_uncertain_finger_with_measurements():
    detector = ShortcutFingerDetector()
    hand = synthetic_hand("11111")
    points = [list(p) for p in hand.landmarks]
    points[8] = [points[5][0] + 0.10, points[5][1] - 0.25, 0.0]
    observation = detector.observe(SimpleNamespace(landmarks=tuple(tuple(p) for p in points)))
    assert observation.uncertain_fingers == ("index",)
    assert observation.reasons[1] == "AMBIGUOUS"
    assert observation.reasons[0] == "EXTENDED"
    text = observation.describe_uncertainty()
    assert text.startswith("index ") and "deg/" in text
    assert len(observation.measures) == len(FINGER_NAMES)


def test_a_two_argument_observation_still_works():
    observation = FingerObservation((True,) * 5, (0.9,) * 5)
    assert observation.pattern == "11111"
    assert observation.uncertain_fingers == ()
    assert observation.describe_uncertainty() == ""


# --------------------------------------------- recognizer: bounded tolerance

def timed(recognizer, hand_pose, times):
    result = None
    for t in times:
        result = recognizer.process(SimpleNamespace(pose=hand_pose), now=t) or result
    return result


def armed_recognizer(**kw):
    kw.setdefault("uncertain_tolerance_frames", 2)
    rec = ShortcutRecognizer(PoseDetector(), **kw)
    timed(rec, NEUTRAL_POSE, [0.00, 0.10, 0.20, 0.30])
    assert rec.armed
    return rec


MINIMIZE = (False, True, False, False, False)


def test_one_uncertain_frame_does_not_drop_a_pending_candidate():
    rec = armed_recognizer()
    assert timed(rec, MINIMIZE, [1.00, 1.10, 1.20]) is None
    assert timed(rec, None, [1.30]) is None
    assert rec.status.startswith("HOLD STEADY")
    assert timed(rec, MINIMIZE, [1.40, 1.50]) == "MINIMIZE_ACTIVE"


def test_tolerated_frames_do_not_count_towards_the_hold():
    rec = armed_recognizer()
    timed(rec, MINIMIZE, [1.00])
    timed(rec, None, [1.10, 1.20])
    # candidate age is 0.38 s but only 2 real frames: needs 4 frames to fire
    assert timed(rec, MINIMIZE, [1.30]) is None
    assert timed(rec, MINIMIZE, [1.40]) is None
    assert timed(rec, MINIMIZE, [1.50]) == "MINIMIZE_ACTIVE"


def test_a_sustained_uncertain_run_clears_the_candidate():
    rec = armed_recognizer()
    timed(rec, MINIMIZE, [1.00, 1.10, 1.20])
    timed(rec, None, [1.30, 1.40, 1.50])           # third uncertain frame exceeds tolerance
    assert rec.status.startswith("UNCERTAIN - HOLD HAND STEADY")
    assert timed(rec, MINIMIZE, [1.60, 1.80, 2.00]) is None   # count restarted
    assert timed(rec, MINIMIZE, [2.20]) == "MINIMIZE_ACTIVE"


def test_an_uncertain_frame_without_a_candidate_is_not_tolerated():
    rec = armed_recognizer()
    timed(rec, None, [1.00])
    assert rec.status.startswith("UNCERTAIN - HOLD HAND STEADY")


def test_zero_tolerance_restores_the_old_behaviour():
    rec = armed_recognizer(uncertain_tolerance_frames=0)
    timed(rec, MINIMIZE, [1.00, 1.10, 1.20])
    timed(rec, None, [1.30])
    assert rec.status.startswith("UNCERTAIN - HOLD HAND STEADY")
    assert timed(rec, MINIMIZE, [1.40, 1.50, 1.60]) is None


def test_a_frame_gap_still_clears_the_candidate_despite_tolerance():
    rec = armed_recognizer()
    timed(rec, MINIMIZE, [1.00, 1.10, 1.20])
    assert timed(rec, MINIMIZE, [2.00, 2.10, 2.20]) is None    # 0.8 s gap restarted the count


def test_tolerance_never_lets_a_command_fire_before_arming():
    rec = ShortcutRecognizer(PoseDetector(), uncertain_tolerance_frames=2)
    timed(rec, MINIMIZE, [0.0, 0.1, 0.2, 0.3, 0.4])
    assert timed(rec, None, [0.5]) is None
    assert timed(rec, MINIMIZE, [0.6, 0.7, 0.8, 0.9]) is None
    assert not rec.armed


def test_the_status_names_the_uncertain_finger_when_arming_is_blocked():
    rec = ShortcutRecognizer(ShortcutFingerDetector(), uncertain_tolerance_frames=0)
    hand = synthetic_hand("11111")
    points = [list(p) for p in hand.landmarks]
    points[8] = [points[5][0] + 0.10, points[5][1] - 0.25, 0.0]
    rec.process(SimpleNamespace(landmarks=tuple(tuple(p) for p in points)), now=0.0)
    assert rec.status.startswith("SHOW CLEAR OPEN PALM TO ARM: index ")


def test_negative_tolerance_is_rejected():
    with pytest.raises(ValueError):
        ShortcutRecognizer(PoseDetector(), uncertain_tolerance_frames=-1)


def test_every_unknown_pose_never_fires_even_when_armed_and_held():
    unknown = [p for p in itertools.product((False, True), repeat=5)
               if p != NEUTRAL_POSE and p not in POSE_TO_COMMAND]
    for pose in unknown:
        rec = armed_recognizer()
        assert timed(rec, pose, [1.0 + 0.1 * i for i in range(12)]) is None, pose


# ------------------------------------------------------- main-loop wiring

@dataclass
class PoseHand:
    handedness: str
    pose: tuple = NEUTRAL_POSE
    score: float = 0.95


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class ScriptTracker:
    """Returns the scripted hand list for each processed frame."""

    def __init__(self, frames):
        self.frames = list(frames)
        self.index = 0

    def process(self, frame):
        hands = self.frames[min(self.index, len(self.frames) - 1)]
        self.index += 1
        return hands

    def draw(self, frame, hands):
        return frame


class ScriptCamera(_Camera):
    """Frame available (True) or lost (False) per loop pass."""

    def __init__(self, flags):
        self.flags = list(flags)
        self.index = 0

    def read_frame(self):
        ok = self.flags[min(self.index, len(self.flags) - 1)]
        self.index += 1
        return (True, super().read_frame()[1]) if ok else (False, None)


class FailingController:
    def __init__(self, error):
        self.error = error
        self.commands = []

    def execute(self, command):
        self.commands.append(command)
        raise self.error


class Harness:
    def __init__(self, frames, *, camera_flags=None, sender=None, min_right_score=0.0,
                 step=0.1, pause_during=()):
        self.clock = Clock()
        self.step = step
        self.pause_during = set(pause_during)
        self.right_rec = _RightRecognizer()
        self.right_ctl = _RightController()
        self.right_ctl.cfg.min_hand_score = min_right_score
        self.left_rec = ShortcutRecognizer(
            PoseDetector(), activation_seconds=0.05, neutral_seconds=0.01,
            minimum_frames=2, neutral_frames=1, max_frame_gap_seconds=10.0,
            clock=self.clock,
        )
        self.sender = RecordingSender()
        self.left_ctl = sender if sender is not None else ShortcutController(sender=self.sender)
        self.texts = []
        self.statuses = []
        self.passes = 0
        self.tracker = ScriptTracker(frames)
        flags = camera_flags if camera_flags is not None else [True] * len(frames)
        self.camera = ScriptCamera(flags)
        self.n = len(flags)

    def show(self, frame):
        self.statuses.append(self.left_text())
        self.passes += 1
        if self.passes in self.pause_during:
            self.right_ctl.paused = True
        self.clock.t += self.step
        return False

    def left_text(self):
        lines = [t for t in self.texts if t.startswith("Left shortcut:")]
        return lines[-1] if lines else ""

    def run(self, monkeypatch):
        original = dual_main.draw_text

        def capture(frame, text, origin, scale, color):
            self.texts.append(text)

        monkeypatch.setattr(dual_main, "draw_text", capture)
        dual_main.run_loop(
            self.camera, self.tracker, self.right_rec, self.right_ctl, _Hotkeys(), self.show,
            clock=self.clock, max_frames=self.n,
            shortcut_recognizer=self.left_rec, shortcut_controller=self.left_ctl,
        )
        monkeypatch.setattr(dual_main, "draw_text", original)
        return self


def both(left_pose, right=True):
    hands = [PoseHand("Left", left_pose)]
    if right:
        hands.insert(0, _Hand("Right"))
    return hands


def test_a_shortcut_failure_stays_visible_and_does_not_stop_the_loop(monkeypatch):
    failing = FailingController(OSError(0, "Windows accepted 0/4 keyboard events"))
    frames = [both(NEUTRAL_POSE)] * 2 + [both((False, True, True, True, True))] * 7 + [both(NEUTRAL_POSE)] * 5
    h = Harness(frames, sender=failing).run(monkeypatch)
    assert failing.commands == ["TASK_VIEW"]
    assert len(h.right_ctl.updated) == len(frames)              # the mouse path never stopped
    failed_at = next(i for i, s in enumerate(h.statuses) if "SHORTCUT FAILED" in s)
    # still shown several frames later, not only for the frame on which it happened
    assert all("SHORTCUT FAILED" in s for s in h.statuses[failed_at:failed_at + 5])


def test_a_shortcut_failure_message_expires(monkeypatch):
    failing = FailingController(OSError(0, "x"))
    frames = [both(NEUTRAL_POSE)] * 2 + [both((False, True, True, True, True))] * 7 + [both(NEUTRAL_POSE)] * 4
    h = Harness(frames, sender=failing, step=2.0).run(monkeypatch)   # 2 s per frame
    flags = ["SHORTCUT FAILED" in s for s in h.statuses]
    assert any(flags) and not flags[-1]


@pytest.mark.parametrize("error", [ctypes.ArgumentError("bad argument"), AttributeError("x"), RuntimeError("y")])
def test_any_error_from_the_shortcut_sender_leaves_the_mouse_path_running(monkeypatch, error):
    failing = FailingController(error)
    frames = [both(NEUTRAL_POSE)] * 2 + [both((False, True, True, True, True))] * 7 + [both(NEUTRAL_POSE)] * 3
    h = Harness(frames, sender=failing).run(monkeypatch)
    assert failing.commands == ["TASK_VIEW"]
    assert len(h.right_ctl.updated) == len(frames)


def test_camera_frame_loss_disarms_the_shortcuts_until_a_fresh_neutral(monkeypatch):
    pose = (False, True, True, True, True)
    frames = [both(NEUTRAL_POSE)] * 2 + [both(pose)] * 6
    flags = [True, True, False, True, True, True, True, True]    # a lost pass before the pose
    h = Harness(frames, camera_flags=flags).run(monkeypatch)
    assert h.sender.calls == []                                   # armed state did not survive the loss


def test_left_hand_loss_resets_only_the_shortcut_recognizer(monkeypatch):
    frames = [both(NEUTRAL_POSE)] * 2 + [[_Hand("Right")]] * 2 + [both(NEUTRAL_POSE)]
    h = Harness(frames).run(monkeypatch)
    assert not hasattr(h.right_rec, "reset_called")               # right recognizer untouched
    assert h.right_ctl.no_hand_calls == 0                         # right hand still serviced
    assert len(h.right_ctl.updated) == len(frames)


def test_a_right_only_frame_never_reaches_the_shortcut_path(monkeypatch):
    h = Harness([[_Hand("Right")]] * 3).run(monkeypatch)
    assert h.sender.calls == []
    assert len(h.right_rec.processed) == 3


def test_a_low_confidence_right_hand_does_not_enter_the_mouse_path(monkeypatch):
    frames = [[_Hand("Right", score=0.5), PoseHand("Left", NEUTRAL_POSE)]] * 2
    h = Harness(frames, min_right_score=0.6).run(monkeypatch)
    assert h.right_rec.processed == [] and h.right_ctl.updated == []
    assert h.right_ctl.no_hand_calls == 2
    assert h.left_rec.armed                                       # the left path is independent


def test_duplicate_right_hands_are_ambiguous_and_the_left_path_is_unaffected(monkeypatch):
    frames = [[_Hand("Right"), _Hand("Right"), PoseHand("Left", NEUTRAL_POSE)]] * 2
    h = Harness(frames).run(monkeypatch)
    assert h.right_rec.processed == [] and h.right_ctl.no_hand_calls == 2
    assert h.left_rec.armed


def test_duplicate_left_hands_are_ambiguous_and_disarm_the_shortcuts(monkeypatch):
    frames = [both(NEUTRAL_POSE)] * 2 + [[_Hand("Right"), PoseHand("Left"), PoseHand("Left")]] * 3
    h = Harness(frames).run(monkeypatch)
    assert not h.left_rec.armed
    assert len(h.right_ctl.updated) == len(frames)


def test_pause_disarms_and_resume_needs_a_fresh_neutral(monkeypatch):
    pose = (False, True, True, True, True)
    frames = (
        [both(NEUTRAL_POSE)] * 2       # armed
        + [both(pose)] * 3              # paused from pass 1 on: held pose must not fire
        + [both(pose)] * 3              # resumed below, still holding the same pose
        + [both(NEUTRAL_POSE)] * 2      # fresh neutral
        + [both(pose)] * 7              # now it may fire
    )
    h = Harness(frames, pause_during={1})
    original_show = h.show
    state = {"n": 0}

    def show(frame):
        state["n"] += 1
        if state["n"] == 5:
            h.right_ctl.paused = False   # resume after the first held-pose stretch
        return original_show(frame)

    h.show = show
    h.run(monkeypatch)
    # the only chord allowed is the one after the fresh neutral
    assert h.sender.calls == [SHORTCUT_KEYS["TASK_VIEW"]]


# ------------------------------------------------------------- hand labels

def test_the_default_hand_label_mode_matches_the_observed_physical_mapping():
    import importlib
    real_main = importlib.import_module("main")
    parser = real_main.build_parser()
    assert parser.parse_args([]).hand_labels == "swap"
    assert parser.parse_args(["--hand-labels", "swap"]).hand_labels == "swap"
    with pytest.raises(SystemExit):
        parser.parse_args(["--hand-labels", "mirror"])
    assert real_main.HAND_LABEL_MODES == {"swap": False, "as-is": True}   # value = HandTracker(mirrored=...)


# ------------------------------------------------------------ shortcut trace

def test_the_shortcut_trace_records_hands_routing_and_per_finger_numbers(monkeypatch, tmp_path):
    import csv
    from shortcut_trace import COLUMNS, ShortcutTrace

    hand = synthetic_hand("11111")
    points = [list(p) for p in hand.landmarks]
    points[8] = [points[5][0] + 0.10, points[5][1] - 0.25, 0.0]       # index borderline
    landmarks = tuple(tuple(p) for p in points)
    left = SimpleNamespace(landmarks=landmarks, handedness="Left", score=0.93)
    right = SimpleNamespace(landmarks=landmarks, handedness="Right", score=0.97)

    rec = ShortcutRecognizer(ShortcutFingerDetector(), uncertain_tolerance_frames=0)
    path = tmp_path / "left.csv"
    trace = ShortcutTrace(str(path))
    rec.process(left, now=0.0)
    trace.record(0.0, [left, right], True, False, rec)
    trace.record(0.1, [right], False, False, rec)                    # left absent
    trace.close()

    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert list(rows[0].keys()) == COLUMNS
    first, second = rows
    assert first["hands_seen"] == "Left:0.93|Right:0.97" and first["left_routed"] == "1"
    assert first["uncertain"] == "index" and first["index_reason"] == "AMBIGUOUS"
    assert first["index_state"] == "" and first["thumb_state"] == "1"
    assert float(first["index_angle"]) > 0 and float(first["index_ratio"]) > 0
    assert second["hands_seen"] == "Right:0.97" and second["left_routed"] == "0"
    assert second["index_angle"] == "" and second["pattern"] == ""


def test_a_failing_shortcut_trace_never_raises():
    from shortcut_trace import ShortcutTrace
    import io
    trace = ShortcutTrace.__new__(ShortcutTrace)
    trace._file = io.StringIO()
    trace._writer = None                     # forces a write error
    trace._flush_every, trace._rows, trace.failed = 1, 0, False
    trace.record(0.0, [], False, False, SimpleNamespace(status="", armed=False))
    assert trace.failed


def test_the_main_loop_writes_one_trace_row_per_frame(monkeypatch):
    class Sink:
        def __init__(self):
            self.rows = []

        def record(self, *args):
            self.rows.append(args)

    h = Harness([both(NEUTRAL_POSE)] * 4)
    sink = Sink()
    original = dual_main.run_loop

    def with_trace(*a, **k):
        k["shortcut_trace"] = sink
        return original(*a, **k)

    monkeypatch.setattr(dual_main, "run_loop", with_trace)
    h.run(monkeypatch)
    assert len(sink.rows) == 4
    assert all(row[2] is True for row in sink.rows)                  # left routed each frame


def test_the_shortcut_trace_option_is_parsed():
    import importlib
    real_main = importlib.import_module("main")
    parser = real_main.build_parser()
    assert parser.parse_args([]).shortcut_trace is None
    assert parser.parse_args(["--shortcut-trace", "x.csv"]).shortcut_trace == "x.csv"


def test_camera_specific_hand_label_default_applies_the_observed_swap():
    """The actual camera reports physical hands opposite to the app roles."""
    import importlib
    camera_source = (Path(__file__).resolve().parents[1] / "python" / "camera.py").read_text(encoding="utf-8")
    assert "cv2.flip(frame, 1)" in camera_source
    real_main = importlib.import_module("main")
    assert real_main.HAND_LABEL_MODES[real_main.DEFAULT_HAND_LABELS] is False     # mirrored=False: swap labels


# ----------------------------------------- thumb thresholds from real frames

def hand_with_thumb_spread(spread, straight_ip=True):
    """synthetic_hand whose thumb tip sits `spread` palm-widths from the index MCP.

    The IP joint is placed on the line between the thumb base and the tip so
    the IP angle is ~180 degrees (the real folded-thumb case: median 170 deg).
    """
    hand = synthetic_hand("11111")
    points = [list(p) for p in hand.landmarks]
    palm_width = ((points[5][0] - points[17][0]) ** 2 + (points[5][1] - points[17][1]) ** 2) ** 0.5
    tip = [points[5][0] - spread * palm_width, points[5][1], 0.0]
    base = points[2]
    points[4] = tip
    if straight_ip:
        points[3] = [(base[0] + tip[0]) / 2, (base[1] + tip[1]) / 2, 0.0]
    return SimpleNamespace(landmarks=tuple(tuple(p) for p in points))


def thumb_after(spreads):
    detector = ShortcutFingerDetector()
    out = None
    for value in spreads:
        out = detector.observe(hand_with_thumb_spread(value))
    return out.states[0], out.reasons[0]


@pytest.mark.parametrize("spread", [0.30, 0.42, 0.50, 0.55, 0.60, 0.65])
def test_a_naturally_tucked_thumb_is_folded_even_with_a_straight_ip_joint(spread):
    # real left-hand frames: folded thumb spread median 0.42, 95th percentile 0.51
    assert thumb_after([spread]) == (False, "FOLDED")


@pytest.mark.parametrize("spread", [0.90, 1.00, 1.09, 1.20, 1.30])
def test_an_open_thumb_is_extended(spread):
    # real left-hand frames: extended thumb spread median 1.09
    assert thumb_after([spread]) == (True, "EXTENDED")


@pytest.mark.parametrize("spread", [0.72, 0.80])
def test_the_gap_between_folded_and_extended_is_uncertain_not_guessed(spread):
    state, reason = thumb_after([spread])
    assert state is None and reason == "AMBIGUOUS"


def test_thumb_hysteresis_holds_each_state_inside_its_band():
    assert thumb_after([1.2, 0.80]) == (True, "EXTENDED")      # stays extended down to 0.75
    assert thumb_after([1.2, 0.70])[0] is None                  # dead band
    assert thumb_after([0.40, 0.72]) == (False, "FOLDED")       # stays folded up to 0.75
    assert thumb_after([0.40, 0.85])[0] is None                 # needs 0.95 to leave folded
    assert thumb_after([0.40, 1.00]) == (True, "EXTENDED")


def test_open_palm_needs_a_clearly_open_thumb():
    detector = ShortcutFingerDetector()
    hand = realistic_hand("11111")
    points = [list(p) for p in hand.landmarks]
    palm_width = abs(points[5][0] - points[17][0])
    points[4] = [points[5][0] - 0.80 * palm_width, points[5][1], 0.0]
    observation = detector.observe(SimpleNamespace(landmarks=tuple(tuple(p) for p in points)))
    assert observation.pose is None and "thumb" in observation.uncertain_fingers


def test_a_recognizer_process_failure_isolated_from_the_pointer_loop(monkeypatch):
    class FailsOnce:
        def __init__(self, inner):
            self.inner = inner
            self.failed = False
            self.status = "READY"

        def set_frame_size(self, width, height):
            self.inner.set_frame_size(width, height)

        def reset(self):
            self.inner.reset()

        def process(self, hand):
            if not self.failed:
                self.failed = True
                raise RuntimeError("synthetic finger detector failure")
            result = self.inner.process(hand)
            self.status = self.inner.status
            return result

    frames = (
        [both(NEUTRAL_POSE)]
        + [both((False, True, False, False, False))] * 7
        + [both(NEUTRAL_POSE)] * 4
    )
    h = Harness(frames)
    h.left_rec = FailsOnce(h.left_rec)
    h.run(monkeypatch)

    assert len(h.right_ctl.updated) == len(frames)
    assert h.sender.calls == []                  # no command without re-arming neutral
    assert any("SHORTCUT FAILED" in status for status in h.statuses)


def test_a_shortcut_reset_failure_does_not_stop_pointer_processing(monkeypatch):
    class ResetFailsOnce:
        def __init__(self, inner):
            self.inner = inner
            self.failed = False
            self.status = "READY"

        def set_frame_size(self, width, height):
            self.inner.set_frame_size(width, height)

        def process(self, hand):
            return self.inner.process(hand)

        def reset(self):
            if not self.failed:
                self.failed = True
                raise RuntimeError("synthetic reset failure")
            self.inner.reset()
            self.status = self.inner.status

    # A missing left hand invokes reset immediately. The first reset fails;
    # the loop retries it and the right-hand path must keep receiving frames.
    frames = [[_Hand("Right")]] * 2 + [both(NEUTRAL_POSE)] * 4
    h = Harness(frames)
    h.left_rec = ResetFailsOnce(h.left_rec)
    h.run(monkeypatch)

    assert len(h.right_ctl.updated) == len(frames)
    assert any("SHORTCUT FAILED" in status for status in h.statuses)


def test_pending_keyboard_release_blocks_commands_until_it_is_confirmed(monkeypatch):
    class RetryingSender:
        def __init__(self):
            self.pending_keys = (0x5B,)
            self.release_attempts = 0
            self.calls = []

        def release_stuck(self):
            self.release_attempts += 1
            if self.release_attempts >= 2:
                self.pending_keys = ()
            return not self.pending_keys

        def send(self, keys):
            self.calls.append(tuple(keys))

    sender = RetryingSender()
    frames = [both(NEUTRAL_POSE)] * 4 + [both(MINIMIZE)] * 7
    h = Harness(frames)
    h.left_ctl = ShortcutController(sender=sender)
    h.run(monkeypatch)

    assert sender.release_attempts == 2
    assert sender.calls == [SHORTCUT_KEYS["MINIMIZE_ACTIVE"]]
    assert len(h.right_ctl.updated) == len(frames)


def test_shortcut_frame_size_setup_is_retried_after_a_failure(monkeypatch):
    class FrameSizeFailsOnce:
        def __init__(self, inner):
            self.inner = inner
            self.calls = 0
            self.status = "READY"

        def set_frame_size(self, width, height):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("synthetic frame-size setup failure")
            self.inner.set_frame_size(width, height)

        def reset(self):
            self.inner.reset()
            self.status = self.inner.status

        def process(self, hand):
            result = self.inner.process(hand)
            self.status = self.inner.status
            return result

    h = Harness([both(NEUTRAL_POSE)] * 5)
    wrapper = FrameSizeFailsOnce(h.left_rec)
    h.left_rec = wrapper
    h.run(monkeypatch)

    assert wrapper.calls == 2
    assert len(h.right_ctl.updated) == 5
    assert any("SHORTCUT FAILED" in status for status in h.statuses)


def test_pending_key_release_is_retried_even_when_the_left_hand_is_missing(monkeypatch):
    class RetryingSender:
        def __init__(self):
            self.pending_keys = (0x5B,)
            self.release_attempts = 0

        def release_stuck(self):
            self.release_attempts += 1
            if self.release_attempts >= 2:
                self.pending_keys = ()
            return not self.pending_keys

        def send(self, keys):
            raise AssertionError("no shortcut should run without a left hand")

    sender = RetryingSender()
    h = Harness([[_Hand("Right")]] * 2)
    h.left_ctl = ShortcutController(sender=sender)
    h.run(monkeypatch)

    assert sender.release_attempts == 2
    assert sender.pending_keys == ()
    assert len(h.right_ctl.updated) == 2


def test_pending_keyboard_release_is_retried_while_camera_has_no_frames(monkeypatch):
    class RetryingSender:
        def __init__(self):
            self.pending_keys = (0x5B,)
            self.release_attempts = 0

        def release_stuck(self):
            self.release_attempts += 1
            if self.release_attempts >= 2:
                self.pending_keys = ()
            return not self.pending_keys

        def send(self, keys):
            raise AssertionError("no shortcut should run without a camera frame")

    sender = RetryingSender()
    h = Harness([both(NEUTRAL_POSE)] * 3, camera_flags=[False] * 3)
    h.left_ctl = ShortcutController(sender=sender)
    h.run(monkeypatch)

    assert sender.release_attempts == 2
    assert sender.pending_keys == ()
    assert len(h.right_ctl.updated) == 0  # no valid frames reached pointer tracking


def test_pending_key_release_status_remains_visible_while_release_is_rejected(monkeypatch):
    class StuckSender:
        def __init__(self):
            self.pending_keys = (0x5B,)
            self.calls = 0

        def release_stuck(self):
            self.calls += 1
            return False

        def send(self, keys):
            raise AssertionError("a new chord must be blocked")

    sender = StuckSender()
    h = Harness([both(NEUTRAL_POSE)] * 7, step=1.0)
    h.left_ctl = ShortcutController(sender=sender)
    h.run(monkeypatch)

    assert sender.calls >= 7
    assert len(h.right_ctl.updated) == 7
    assert all("KEY RELEASE PENDING - RETRYING" in status for status in h.statuses)


def test_pending_key_release_is_retried_even_when_shortcut_frame_setup_fails(monkeypatch):
    class FrameSizeFailsOnce:
        def __init__(self, inner):
            self.inner = inner
            self.calls = 0
            self.status = "READY"

        def set_frame_size(self, width, height):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("synthetic frame-size setup failure")
            self.inner.set_frame_size(width, height)

        def reset(self):
            self.inner.reset()
            self.status = self.inner.status

        def process(self, hand):
            result = self.inner.process(hand)
            self.status = self.inner.status
            return result

    class RetryingSender:
        def __init__(self):
            self.pending_keys = (0x5B,)
            self.release_attempts = 0

        def release_stuck(self):
            self.release_attempts += 1
            if self.release_attempts >= 2:
                self.pending_keys = ()
            return not self.pending_keys

        def send(self, keys):
            raise AssertionError("no command should fire during recovery")

    sender = RetryingSender()
    h = Harness([both(NEUTRAL_POSE)] * 4)
    h.left_rec = FrameSizeFailsOnce(h.left_rec)
    h.left_ctl = ShortcutController(sender=sender)
    h.run(monkeypatch)

    assert h.left_rec.calls == 2
    assert sender.release_attempts == 2
    assert sender.pending_keys == ()
    assert len(h.right_ctl.updated) == 4



def test_main_loop_samples_foreground_history_on_frames_and_camera_gaps(monkeypatch):
    class ForegroundHistory:
        def __init__(self):
            self.observations = 0

        def observe_foreground(self):
            self.observations += 1

        def maximize_next_minimized(self):
            return None

    frames = [both(NEUTRAL_POSE)] * 3
    h = Harness(frames, camera_flags=[True, False, True])
    history = ForegroundHistory()
    h.left_ctl = ShortcutController(sender=h.sender, window_cycler=history)
    h.run(monkeypatch)

    assert history.observations == 3
    assert len(h.right_ctl.updated) == 2



def test_foreground_history_failure_does_not_block_pending_keyboard_cleanup(monkeypatch):
    class RetryingSender:
        def __init__(self):
            self.pending_keys = (0x5B,)
            self.release_attempts = 0
            self.calls = []

        def release_stuck(self):
            self.release_attempts += 1
            self.pending_keys = ()
            return True

        def send(self, keys):
            self.calls.append(tuple(keys))

    class FailingForegroundHistory:
        def observe_foreground(self):
            raise OSError("foreground window query failed")

        def maximize_next_minimized(self):
            return None

    sender = RetryingSender()
    h = Harness([both(NEUTRAL_POSE)] * 3)
    h.left_ctl = ShortcutController(sender=sender, window_cycler=FailingForegroundHistory())
    h.run(monkeypatch)

    assert sender.release_attempts == 1
    assert sender.pending_keys == ()
    assert len(h.right_ctl.updated) == 3
