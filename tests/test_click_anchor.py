"""The click anchor rewinds a fixed amount of time, not a number of frames (2c).

Pressing a pinch disturbs the tracked fingertip (the Heisenberg effect), so a
click must land where the finger pointed shortly before the pinch started.
A frame count made that lookback depend on the camera rate: 5 frames is 83 ms
at 60 fps but 333 ms at 15 fps.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pointer_controller import PointerConfig  # noqa: E402
from test_pointer_controller import MOVE, NONE, Rig, make_hand  # noqa: E402


def move_for(rig, seconds):
    """Point with a tip that moves at 0.2 normalised units per second."""
    for _ in range(int(round(seconds / rig.dt))):
        upcoming = rig.t + rig.dt
        rig.step(make_hand((0.2 + 0.2 * upcoming, 0.5)), MOVE)


def pinch_at(rig, middle=None):
    upcoming = rig.t + rig.dt
    rig.step(make_hand((0.2 + 0.2 * upcoming, 0.5), pinch=0.10), NONE)
    return upcoming


@pytest.mark.parametrize("fps", [15, 60])
def test_anchor_rewinds_about_200ms_at_any_frame_rate(fps):
    rig = Rig()
    rig.dt = 1.0 / fps
    move_for(rig, 1.0)

    pinch_t = pinch_at(rig)
    anchor_x = rig.ctl.pinch_anchor[0]

    expected_x = 0.2 + 0.2 * (pinch_t - rig.ctl.cfg.pinch_anchor_seconds)
    # One camera frame of position uncertainty, plus the integer pixel mapping.
    tolerance = 0.2 * rig.dt * 1919 + 2
    assert anchor_x == pytest.approx(expected_x * 1919, abs=tolerance)


def test_history_holds_a_time_window_not_a_frame_count():
    counts = {}
    for fps in (15, 60):
        rig = Rig()
        rig.dt = 1.0 / fps
        move_for(rig, 1.0)
        pinch_t = pinch_at(rig)
        timestamps = [sample[0] for sample in rig.ctl.cursor_history]
        assert timestamps and min(timestamps) >= pinch_t - rig.ctl.cfg.pinch_anchor_seconds - 1e-9
        counts[fps] = len(timestamps)

    assert counts[60] > counts[15]                       # more samples, same duration
    assert counts[15] <= 5 and counts[60] >= 9


def test_falling_back_to_the_current_cursor_when_the_window_is_empty():
    rig = Rig()
    rig.aim(tip=(0.7, 0.5), frames=6)
    rig.lost(0.5)                                        # long gap: history stale
    rig.step(make_hand((0.7, 0.5)), MOVE)                # open hand: neutral again
    rig.ctl.cursor_history.clear()                       # no sample left in the window
    rig.step(make_hand((0.7, 0.5), pinch=0.10), NONE)
    assert rig.ctl.pinch_anchor is not None              # no crash, falls back


@pytest.mark.parametrize(
    "bad",
    [
        {"pinch_anchor_seconds": 0},
        {"pinch_anchor_seconds": -0.2},
        {"pinch_anchor_seconds": float("nan")},
        {"pinch_anchor_seconds": float("inf")},
    ],
)
def test_anchor_window_is_validated(bad):
    with pytest.raises(ValueError):
        PointerConfig(**bad)
