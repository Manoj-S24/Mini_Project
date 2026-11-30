"""Double click: two quick left pinches within the configurable window (2b).

The first click is delivered immediately (a single click must never wait for
the window). When a second short pinch ends inside the window and lands within
double_click_snap_px of the first click, its click is snapped onto the first
click's position, so Windows pairs the two clicks into one double click despite
hand tremor. A second pinch aimed at a different target is never redirected
(see test_audit_fixes.py for that rule).
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pointer_controller import PointerConfig  # noqa: E402
from test_pointer_controller import NONE, Rig, make_hand  # noqa: E402

AIM_A = (0.8, 0.5)          # maps to (1535, 539) with the fake engine
AIM_B = (0.2, 0.5)          # maps to (383, 539)
POS_A = (1535, 539)
POS_B = (383, 539)


def quick_pinch(rig, tip, frames=2):
    """One short left pinch: well under hold_threshold (0.25 s)."""
    for _ in range(frames):
        rig.step(make_hand(tip, pinch=0.10), NONE)
    rig.step(make_hand(tip, pinch=0.90), NONE)


def click_positions(rig):
    return [event[1:] for event in rig.mouse.kinds("click")]


def test_two_quick_pinches_give_one_double_click_at_the_locked_position():
    rig = Rig(release_glide_seconds=0.0)
    rig.aim(tip=AIM_A, frames=6)
    quick_pinch(rig, AIM_A)
    assert click_positions(rig) == [POS_A]                 # first click is immediate

    # Tremor: the second pinch is a few pixels away, still inside the 0.4 s window.
    near = (AIM_A[0] + 0.004, AIM_A[1])                    # about 8 px
    rig.aim(tip=near, frames=8)
    quick_pinch(rig, near)

    positions = click_positions(rig)
    assert len(positions) == 2                             # one pair, not one per pinch
    assert positions[0] == POS_A
    assert positions[1] == POS_A                           # snapped onto the first click


def test_a_second_pinch_after_the_window_clicks_where_it_happened():
    rig = Rig(release_glide_seconds=0.0)
    rig.aim(tip=AIM_A, frames=6)
    quick_pinch(rig, AIM_A)

    rig.aim(tip=AIM_B, frames=10)                              # 13 frames after release = 0.43 s
    quick_pinch(rig, AIM_B)

    assert click_positions(rig) == [POS_A, POS_B]


def test_the_window_is_configurable_and_zero_disables_pairing():
    rig = Rig(release_glide_seconds=0.0, double_click_window=0.0)
    rig.aim(tip=AIM_A, frames=6)
    quick_pinch(rig, AIM_A)
    rig.aim(tip=AIM_B, frames=8)
    quick_pinch(rig, AIM_B)
    assert click_positions(rig) == [POS_A, POS_B]


def test_a_drag_breaks_the_pair():
    rig = Rig(release_glide_seconds=0.0, double_click_window=2.0)                     # generous on purpose
    rig.aim(tip=AIM_A, frames=6)
    quick_pinch(rig, AIM_A)                                # candidate click at A

    for _ in range(10):                                    # hold: becomes a drag
        rig.step(make_hand(AIM_A, pinch=0.10), NONE)
    assert rig.ctl.dragging
    rig.step(make_hand(AIM_A, pinch=0.90), NONE)           # drop

    rig.aim(tip=AIM_B, frames=8)
    quick_pinch(rig, AIM_B)
    # The drag cancelled the candidate, so this is a new single click at B.
    assert click_positions(rig) == [POS_A, POS_B]


def test_a_third_quick_pinch_starts_a_new_pair():
    rig = Rig(release_glide_seconds=0.0)
    rig.aim(tip=AIM_A, frames=6)
    quick_pinch(rig, AIM_A)
    quick_pinch(rig, AIM_A)                                # double click (pair)
    quick_pinch(rig, AIM_A)                                # first click of a new pair
    assert len(click_positions(rig)) == 3
    assert click_positions(rig)[1] == click_positions(rig)[2] == POS_A


@pytest.mark.parametrize(
    "bad",
    [
        {"double_click_window": -0.1},
        {"double_click_window": float("nan")},
        {"double_click_window": float("inf")},
    ],
)
def test_double_click_window_is_validated(bad):
    with pytest.raises(ValueError):
        PointerConfig(**bad)
