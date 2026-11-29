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
