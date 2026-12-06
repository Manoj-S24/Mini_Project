"""Right click: thumb-tip to middle-tip pinch (feature 2a).

The right pinch must be a separate gesture from the thumb-index left pinch:
it fires once on release, ignores anything below the release threshold, and
never fires while a left click, drag, scroll or fist is in progress.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pointer_controller import PointerConfig, right_pinch_ratio  # noqa: E402
from test_pointer_controller import (  # noqa: E402
    H,
    MOVE,
    NONE,
    SCREEN,
    W,
    Rig,
    make_hand,
    scroll,
)


def test_right_pinch_ratio_uses_thumb_to_middle_distance():
    assert right_pinch_ratio(make_hand(middle_pinch=0.25), W, H) == pytest.approx(0.25)
    # Same hand size, same ratio: the measure does not depend on where the hand is.
    assert right_pinch_ratio(make_hand((0.9, 0.1), middle_pinch=0.25), W, H) == pytest.approx(0.25)


def test_right_click_fires_once_on_release_not_while_pinched():
    rig = Rig()
    rig.aim()
    for _ in range(4):
        rig.step(make_hand(middle_pinch=0.10), NONE)
    assert rig.ctl.right_pinching
    assert not rig.mouse.kinds("right_click")

    rig.step(make_hand(middle_pinch=0.45), NONE)          # above 0.40 release
    assert not rig.ctl.right_pinching
    assert len(rig.mouse.kinds("right_click")) == 1

    rig.step(make_hand(middle_pinch=0.45), NONE)          # stays open: no retrigger
    assert len(rig.mouse.kinds("right_click")) == 1


def test_right_pinch_hysteresis_between_028_and_040():
    rig = Rig()
    rig.aim()
    rig.step(make_hand(middle_pinch=0.10), NONE)
    for _ in range(4):
        rig.step(make_hand(middle_pinch=0.35), NONE)      # 0.28 < 0.35 < 0.40
    assert rig.ctl.right_pinching and not rig.mouse.kinds("right_click")

    rig.step(make_hand(middle_pinch=0.41), NONE)
    assert not rig.ctl.right_pinching
    assert len(rig.mouse.kinds("right_click")) == 1


def test_no_right_click_while_a_left_pinch_or_drag_is_active():
    rig = Rig()
    rig.aim()
    rig.step(make_hand(pinch=0.10, middle_pinch=0.10), NONE)
    assert rig.ctl.pinching and not rig.ctl.right_pinching

    for _ in range(10):                                   # hold: becomes a left drag
        rig.step(make_hand(pinch=0.10, middle_pinch=0.10), NONE)
    assert rig.ctl.dragging and not rig.ctl.right_pinching

    rig.step(make_hand(pinch=0.10, middle_pinch=0.90), NONE)   # right fingers open
    assert not rig.mouse.kinds("right_click")

    rig.step(make_hand(pinch=0.90, middle_pinch=0.90), NONE)   # left drag released
    assert not rig.mouse.kinds("right_click")
    assert len(rig.mouse.kinds("up")) == 1


def test_no_right_click_in_scroll_mode():
    rig = Rig()
    rig.aim()
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), scroll("NONE"))
    rig.step(make_hand(middle_pinch=0.90), scroll("NONE"))
    assert not rig.mouse.kinds("right_click")
    assert not rig.ctl.right_pinching


def test_fist_never_starts_a_right_pinch():
    rig = Rig()
    rig.aim()
    rig.step(make_hand(middle_pinch=0.10), NONE, fist=True)
    assert not rig.ctl.right_pinching
    rig.step(make_hand(middle_pinch=0.90), NONE, fist=True)
    assert not rig.mouse.kinds("right_click")


def test_no_ghost_right_click_after_hand_loss():
    rig = Rig()
    rig.aim()
    rig.step(make_hand(middle_pinch=0.10), NONE)
    assert rig.ctl.right_pinching

    rig.lost(0.5)                                         # tracking really lost
    assert not rig.ctl.right_pinching
    assert not rig.mouse.kinds("right_click")

    rig.mouse.events.clear()
    for _ in range(10):                                   # returns still right-pinched
        rig.step(make_hand(middle_pinch=0.10), NONE)
    rig.step(make_hand(middle_pinch=0.90), NONE)          # opens: still no click
    assert not rig.mouse.kinds("right_click")

    rig.step(make_hand(middle_pinch=0.10), NONE)          # a fresh pinch now counts
    rig.step(make_hand(middle_pinch=0.90), NONE)
    assert len(rig.mouse.kinds("right_click")) == 1


@pytest.mark.parametrize(
    "bad",
    [
        {"right_pinch_threshold": 0.5, "right_release_threshold": 0.4},
        {"right_pinch_threshold": 0.0},
        {"right_pinch_threshold": 0.3, "right_release_threshold": 0.3},
        {"right_release_threshold": float("nan")},
    ],
)
def test_right_click_thresholds_are_validated(bad):
    with pytest.raises(ValueError):
        PointerConfig(**bad)


# ----------------------------------------------------------------------
# Stable cursor: a right click must land where you aimed, like a mouse.
#
# A real mouse does not move while its button is pressed. Closing the thumb
# onto the middle finger disturbs the tracked index fingertip, so without a
# freeze the cursor drifts off small targets (title-bar buttons, taskbar
# icons) before the click is delivered. These tests replay that disturbance
# with the pointing gesture still recognised as MOVE, which is what a real
# hand produces, so the cursor would follow the drifting fingertip.
# ----------------------------------------------------------------------


SCREEN_W = SCREEN[0]


def _moves(rig, since=0):
    return [e for e in rig.mouse.events[since:] if e[0] == "move"]


def test_right_click_lands_where_you_aimed_even_when_the_fingertip_drifts():
    rig = Rig()
    rig.aim(tip=(0.50, 0.50))
    aimed = tuple(rig.mouse.position())

    for i in range(6):                       # the tip slides 2 % of the frame per frame
        rig.step(make_hand((0.50 + 0.02 * (i + 1), 0.50), middle_pinch=0.10), MOVE)
    assert not rig.mouse.kinds("right_click")

    rig.step(make_hand((0.62, 0.50), middle_pinch=0.60), MOVE)     # pinch opens
    (click,) = rig.mouse.kinds("right_click")
    assert click[1:] == aimed


def test_cursor_does_not_move_while_the_right_pinch_is_held():
    rig = Rig()
    rig.aim(tip=(0.50, 0.50))
    aimed = tuple(rig.mouse.position())
    start = len(rig.mouse.events)

    for i in range(8):
        rig.step(make_hand((0.50 + 0.02 * (i + 1), 0.50), middle_pinch=0.10), MOVE)
    rig.step(make_hand((0.70, 0.50), middle_pinch=0.60), MOVE)

    # The only motion allowed is parking the cursor at the aimed position.
    assert all(e[1:] == aimed for e in _moves(rig, start))


@pytest.mark.parametrize(
    "aim, step",
    [
        ((0.50, 0.01), (0.0, 0.03)),         # top edge: title-bar buttons
        ((0.50, 0.99), (0.0, -0.03)),        # bottom edge: taskbar buttons
        ((0.01, 0.50), (0.03, 0.0)),         # left edge
        ((0.99, 0.50), (-0.03, 0.0)),        # right edge
    ],
)
def test_right_click_is_exact_at_every_screen_edge(aim, step):
    rig = Rig()
    rig.aim(tip=aim)
    aimed = tuple(rig.mouse.position())

    for i in range(6):
        tip = (aim[0] + step[0] * (i + 1), aim[1] + step[1] * (i + 1))
        rig.step(make_hand(tip, middle_pinch=0.10), MOVE)
    rig.step(make_hand(tip, middle_pinch=0.60), MOVE)

    (click,) = rig.mouse.kinds("right_click")
    assert click[1:] == aimed


def test_right_click_uses_the_position_from_before_the_fingers_closed():
    rig = Rig()
    xs = [0.40 + 0.01 * i for i in range(12)]            # hand glides right while aiming
    for x in xs:
        rig.step(make_hand((x, 0.50)), MOVE)
    latest = rig.mouse.position()[0]

    tip = (xs[-1] + 0.01, 0.50)
    rig.step(make_hand(tip, middle_pinch=0.10), MOVE)    # pinch confirmed
    rig.step(make_hand(tip, middle_pinch=0.60), MOVE)    # and released

    (click,) = rig.mouse.kinds("right_click")
    # Same 200 ms lookback as the left click: five or six frames back, not "now".
    assert click[1] in {int(xs[6] * (SCREEN_W - 1)), int(xs[7] * (SCREEN_W - 1))}
    assert click[1] < latest


def test_cursor_stays_put_briefly_after_the_click_then_follows_the_hand_again():
    rig = Rig()
    rig.aim()
    for _ in range(4):
        rig.step(make_hand(middle_pinch=0.10), MOVE)
    rig.step(make_hand((0.55, 0.50), middle_pinch=0.60), MOVE)       # click
    assert len(rig.mouse.kinds("right_click")) == 1

    mark = len(rig.mouse.events)
    for _ in range(4):                                   # 0.13 s: inside the 0.20 s hold
        rig.step(make_hand((0.70, 0.50)), MOVE)
    assert not _moves(rig, mark)

    for _ in range(6):                                   # past the hold
        rig.step(make_hand((0.70, 0.50)), MOVE)
    assert _moves(rig, mark)


def test_zero_settle_time_disables_the_hold_after_the_click():
    rig = Rig(right_click_settle=0.0)
    rig.aim()
    for _ in range(4):
        rig.step(make_hand(middle_pinch=0.10), MOVE)
    rig.step(make_hand((0.55, 0.50), middle_pinch=0.60), MOVE)
    mark = len(rig.mouse.events)
    rig.step(make_hand((0.70, 0.50)), MOVE)
    assert _moves(rig, mark)


def test_a_right_pinch_held_too_long_is_abandoned_and_unfreezes_the_cursor():
    rig = Rig()
    rig.aim()
    for _ in range(45):                                  # 1.5 s > the 1.0 s limit
        rig.step(make_hand((0.70, 0.50), middle_pinch=0.10), MOVE)
    assert rig.mouse.position()[0] == int(0.70 * (SCREEN_W - 1))     # following again

    rig.step(make_hand((0.70, 0.50), middle_pinch=0.60), MOVE)
    assert not rig.mouse.kinds("right_click")            # an abandoned pinch never clicks

    rig.step(make_hand((0.70, 0.50), middle_pinch=0.10), MOVE)       # a fresh one still works
    rig.step(make_hand((0.70, 0.50), middle_pinch=0.60), MOVE)
    assert len(rig.mouse.kinds("right_click")) == 1


def test_entering_scroll_mode_releases_the_right_pinch_freeze():
    rig = Rig()
    rig.aim()
    rig.step(make_hand(middle_pinch=0.10), MOVE)
    assert rig.ctl.right_pinching

    rig.step(make_hand(middle_pinch=0.10), scroll("NONE"))
    assert not rig.ctl.right_pinching

    mark = len(rig.mouse.events)
    rig.step(make_hand((0.70, 0.50)), MOVE)
    assert _moves(rig, mark)                             # not stuck frozen


def test_tracking_loss_clears_a_pending_hold():
    rig = Rig()
    rig.aim()
    for _ in range(4):
        rig.step(make_hand(middle_pinch=0.10), MOVE)
    rig.step(make_hand(middle_pinch=0.60), MOVE)         # click, hold armed
    rig.lost(0.5)

    mark = len(rig.mouse.events)
    for _ in range(3):
        rig.step(make_hand((0.70, 0.50)), MOVE)
    assert _moves(rig, mark)


@pytest.mark.parametrize(
    "bad",
    [
        {"right_pinch_timeout": 0.0},
        {"right_pinch_timeout": -1.0},
        {"right_pinch_timeout": float("nan")},
        {"right_pinch_timeout": float("inf")},
        {"right_click_settle": -0.1},
        {"right_click_settle": float("nan")},
        {"right_click_settle": float("inf")},
    ],
)
def test_right_click_timing_settings_are_validated(bad):
    with pytest.raises(ValueError):
        PointerConfig(**bad)
