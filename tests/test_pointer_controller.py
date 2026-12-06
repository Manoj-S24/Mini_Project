"""Replay tests for the pointer state machine (no camera, no real mouse)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from gesture_recognizer import GestureResult  # noqa: E402
from hand_tracker import Hand  # noqa: E402
from pointer_controller import PointerConfig, PointerController, pinch_ratio  # noqa: E402

W, H = 640, 480
SCREEN = (1920, 1080)


class FakeMouse:
    def __init__(self):
        self.events = []
        self.hscroll_units = []     # units_per_tick the controller asked for
        self._pos = (500, 500)

    def move(self, x, y):
        self._pos = (x, y)
        self.events.append(("move", x, y))

    def down(self):
        self.events.append(("down",))

    def up(self):
        self.events.append(("up",))

    def click(self):
        self.events.append(("click", *self._pos))

    def right_click(self):
        self.events.append(("right_click", *self._pos))

    def scroll(self, units):
        self.events.append(("scroll", units))

    def hscroll(self, direction, ticks, units_per_tick=None):
        self.events.append(("hscroll", direction, ticks))
        self.hscroll_units.append(units_per_tick)

    def position(self):
        return self._pos

    def kinds(self, name):
        return [e for e in self.events if e[0] == name]


class FakeEngine:
    """No smoothing: maps the 0..1 tip straight to the screen."""

    def __init__(self):
        self.resets = 0

    def smooth_map(self, x, y, alpha, w, h):
        return (int(x * (w - 1)), int(y * (h - 1)))

    def reset(self):
        self.resets += 1


def make_hand(tip=(0.5, 0.5), pinch=None, score=0.9, middle_pinch=None):
    """Build a hand for the state machine.

    pinch        -- None = open, r = thumb-index distance in knuckle widths
    middle_pinch -- None = open, r = thumb-middle distance in knuckle widths
    """
    lm = [(0.0, 0.0, 0.0)] * 21
    lm = list(lm)
    lm[5] = (0.4, 0.5, 0.0)
    lm[17] = (0.6, 0.5, 0.0)            # knuckle width = 0.2 * 640 = 128 px
    lm[8] = (tip[0], tip[1], 0.0)
    ratio = 1.0 if pinch is None else pinch
    lm[4] = (tip[0] + ratio * 0.2, tip[1], 0.0)
    middle_ratio = 1.0 if middle_pinch is None else middle_pinch
    lm[12] = (lm[4][0] + middle_ratio * 0.2, tip[1], 0.0)
    return Hand(landmarks=tuple(lm), handedness="Right", score=score)


MOVE = GestureResult("MOVE")
NONE = GestureResult("NONE")


def scroll(direction, amount=1.0):
    return GestureResult("SCROLL_MODE", direction, 0.0, 0.0, amount)


class Rig:
    def __init__(self, **cfg):
        self.mouse = FakeMouse()
        self.engine = FakeEngine()
        self.ctl = PointerController(self.mouse, self.engine, SCREEN, PointerConfig(**cfg))
        self.t = 0.0
        self.dt = 1 / 30

    def step(self, hand, result, fist=False):
        self.t += self.dt
        return self.ctl.update(hand, result, lambda: fist, W, H, self.t, self.dt)

    def lost(self, seconds):
        status = None
        end = self.t + seconds
        while self.t < end - 1e-9:
            self.t += self.dt
            status = self.ctl.no_hand(self.t)
        return status

    def aim(self, frames=6, tip=(0.5, 0.5)):
        for _ in range(frames):
            self.step(make_hand(tip), MOVE)


def test_pinch_ratio_is_distance_independent():
    near = make_hand(pinch=0.25)
    assert pinch_ratio(near, W, H) == pytest.approx(0.25)


def test_move_follows_fingertip_and_stays_off_corners():
    rig = Rig()
    status = rig.step(make_hand((0.5, 0.5)), MOVE)
    assert status.cursor == (959, 539)
    status = rig.step(make_hand((0.0, 0.0)), MOVE)
    assert status.cursor == (1, 1)
    status = rig.step(make_hand((1.0, 1.0)), MOVE)
    assert status.cursor == (SCREEN[0] - 2, SCREEN[1] - 2)


def test_short_pinch_is_exactly_one_click_where_you_aimed():
    rig = Rig()
    rig.aim(frames=6)
    aimed = rig.ctl.cursor_history[0][1:]
    rig.mouse.events.clear()

    for _ in range(3):                                   # 0.1 s < hold 0.25 s
        rig.step(make_hand(pinch=0.1), NONE)
    rig.step(make_hand(pinch=0.9), NONE)                 # release

    assert rig.mouse.events[0] == ("move", *aimed)       # cursor frozen at aim point
    assert len(rig.mouse.kinds("click")) == 1
    assert not rig.mouse.kinds("down") and not rig.mouse.kinds("up")


def test_cursor_is_frozen_while_pinching():
    rig = Rig()
    rig.aim()
    rig.step(make_hand((0.5, 0.5), pinch=0.1), NONE)
    rig.mouse.events.clear()
    rig.step(make_hand((0.9, 0.9), pinch=0.1), NONE)     # finger drifts while pinching
    assert not rig.mouse.kinds("move")


def test_hysteresis_between_thresholds_keeps_the_pinch():
    rig = Rig()
    rig.aim()
    rig.step(make_hand(pinch=0.1), NONE)
    for _ in range(3):
        rig.step(make_hand(pinch=0.40), NONE)            # 0.33 < 0.40 < 0.47: still pinched
    assert rig.ctl.pinching and not rig.mouse.kinds("click")
    rig.step(make_hand(pinch=0.50), NONE)                # above release threshold
    assert not rig.ctl.pinching and len(rig.mouse.kinds("click")) == 1


def test_hold_becomes_drag_without_a_jump_then_releases_once():
    rig = Rig()
    rig.aim(tip=(0.5, 0.5))
    anchor_before = rig.ctl.cursor_history[0][1:]
    for _ in range(10):                                  # 0.33 s >= hold 0.25 s
        rig.step(make_hand((0.5, 0.5), pinch=0.1), NONE)
    assert rig.ctl.dragging and len(rig.mouse.kinds("down")) == 1

    rig.mouse.events.clear()
    rig.step(make_hand((0.5, 0.5), pinch=0.1), NONE)
    first = rig.mouse.kinds("move")[0]
    assert (first[1], first[2]) == pytest.approx(anchor_before, abs=1)   # continues from anchor

    rig.step(make_hand((0.6, 0.5), pinch=0.1), NONE)
    second = rig.mouse.kinds("move")[1]
    assert second[1] > first[1]                          # follows the finger

    rig.step(make_hand((0.6, 0.5), pinch=0.9), NONE)
    assert len(rig.mouse.kinds("up")) == 1 and not rig.mouse.kinds("click")


def test_fist_never_starts_a_pinch():
    rig = Rig()
    rig.aim()
    rig.step(make_hand(pinch=0.05), NONE, fist=True)
    assert not rig.ctl.pinching and not rig.mouse.kinds("click")


def test_scroll_mode_releases_a_drag_and_scrolls():
    rig = Rig()
    rig.aim()
    for _ in range(10):
        rig.step(make_hand(pinch=0.1), NONE)
    assert rig.ctl.dragging
    rig.step(make_hand(), scroll("NONE"))
    assert not rig.ctl.dragging and len(rig.mouse.kinds("up")) == 1

    rig.mouse.events.clear()
    for _ in range(5):                                   # 6 ticks/s * 1/30 s = 0.2 tick per frame
        rig.step(make_hand(), scroll("UP"))
    assert rig.mouse.kinds("scroll") == [("scroll", 200)]

    rig.mouse.events.clear()
    for _ in range(5):
        rig.step(make_hand(), scroll("DOWN"))
    assert rig.mouse.kinds("scroll") == [("scroll", -200)]

    rig.mouse.events.clear()
    for _ in range(5):
        rig.step(make_hand(), scroll("LEFT"))
    assert rig.mouse.kinds("hscroll") == [("hscroll", "LEFT", 1)]


def test_brief_hand_loss_keeps_the_drag_alive():
    rig = Rig()
    rig.aim()
    for _ in range(10):
        rig.step(make_hand(pinch=0.1), NONE)
    assert rig.ctl.dragging

    status = rig.lost(0.10)                              # < lost_grace 0.20 s
    assert status.label == "HOLD" and rig.ctl.dragging and not rig.mouse.kinds("up")

    rig.step(make_hand(pinch=0.1), NONE)                 # hand is back
    assert rig.ctl.dragging and not rig.mouse.kinds("up")


def test_long_hand_loss_releases_the_button_exactly_once():
    rig = Rig()
    rig.aim()
    for _ in range(10):
        rig.step(make_hand(pinch=0.1), NONE)

    flags = []
    for _ in range(20):
        rig.t += rig.dt
        flags.append(rig.ctl.no_hand(rig.t).tracking_lost)

    assert len(rig.mouse.kinds("up")) == 1
    assert flags.count(True) == 1
    assert not rig.ctl.dragging


def test_no_ghost_click_when_hand_returns_already_pinched():
    rig = Rig()
    rig.aim()
    rig.lost(0.5)                                        # tracking really lost
    rig.mouse.events.clear()

    for _ in range(15):                                  # returns pinched, holds it
        rig.step(make_hand(pinch=0.1), NONE)
    assert not rig.mouse.kinds("click") and not rig.mouse.kinds("down")

    rig.step(make_hand(pinch=0.9), NONE)                 # opens: neutral again
    rig.step(make_hand(pinch=0.1), NONE)                 # a fresh pinch counts
    rig.step(make_hand(pinch=0.9), NONE)
    assert len(rig.mouse.kinds("click")) == 1


def test_pause_releases_everything_and_resume_needs_a_neutral_hand():
    rig = Rig()
    rig.aim()
    for _ in range(10):
        rig.step(make_hand(pinch=0.1), NONE)
    assert rig.ctl.dragging

    assert rig.ctl.toggle_pause() is True
    assert len(rig.mouse.kinds("up")) == 1
    rig.mouse.events.clear()
    assert rig.step(make_hand(), MOVE).label == "PAUSED"
    assert rig.ctl.no_hand(rig.t).label == "PAUSED"
    assert not rig.mouse.events

    assert rig.ctl.toggle_pause() is False
    rig.step(make_hand(pinch=0.1), NONE)                 # still pinched on resume
    assert not rig.ctl.pinching
    rig.step(make_hand(pinch=0.9), NONE)
    rig.step(make_hand(pinch=0.1), NONE)
    assert rig.ctl.pinching


def test_release_all_is_safe_when_nothing_is_held():
    rig = Rig()
    rig.ctl.release_all()
    assert not rig.mouse.kinds("up")


@pytest.mark.parametrize(
    "bad",
    [
        {"pinch_threshold": 0.5, "release_threshold": 0.4},
        {"hold_threshold": 0.0},
        {"active_region": 0.0},
        {"smoothing_alpha": 1.5},
        {"pinch_anchor_seconds": 0},
        {"min_hand_score": 2.0},
        {"lost_grace": -1.0},
    ],
)
def test_config_validation(bad):
    with pytest.raises(ValueError):
        PointerConfig(**bad)


def test_invalid_screen_is_rejected():
    with pytest.raises(ValueError):
        PointerController(FakeMouse(), FakeEngine(), (2, 1080))
