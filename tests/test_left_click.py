"""Left click sensitivity: fist override, live diagnostics, tunable thresholds.

The pinch itself is unchanged (0.33 start / 0.47 release by default); these
tests cover the reliability helpers that let a real thumb-index pinch click
even when the fist classifier or a strict threshold would otherwise hide it.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pointer_controller import PointerConfig  # noqa: E402
from test_pointer_controller import NONE, Rig, make_hand  # noqa: E402


def test_a_tight_pinch_beats_a_fist_classification():
    """Fingertips this close are a pinch, not a fist: the click must work."""
    rig = Rig(fist_override_ratio=0.18)                  # opt-in override
    rig.aim()
    rig.step(make_hand(pinch=0.10), NONE, fist=True)
    assert rig.ctl.pinching

    rig.step(make_hand(pinch=0.90), NONE)                # release
    assert len(rig.mouse.kinds("click")) == 1


def test_a_looser_pinch_is_still_vetoed_by_a_fist():
    rig = Rig(fist_override_ratio=0.18)
    rig.aim()
    rig.step(make_hand(pinch=0.25), NONE, fist=True)     # > fist_override 0.18
    assert not rig.ctl.pinching


def test_fist_override_zero_disables_the_override():
    rig = Rig(fist_override_ratio=0.0)
    rig.aim()
    rig.step(make_hand(pinch=0.10), NONE, fist=True)
    assert not rig.ctl.pinching


def test_min_pinch_ratio_is_recorded_for_the_overlay():
    rig = Rig()
    rig.aim()
    for ratio in (0.50, 0.42, 0.31, 0.60):
        rig.step(make_hand(pinch=ratio), NONE)
    assert rig.ctl.min_pinch_ratio == pytest.approx(0.31)


@pytest.mark.parametrize(
    "bad",
    [
        {"fist_override_ratio": -0.1},
        {"fist_override_ratio": 0.33},
        {"fist_override_ratio": float("nan")},
        {"pinch_threshold": 0.5},                        # > default release
    ],
)
def test_new_config_values_are_validated(bad):
    with pytest.raises(ValueError):
        PointerConfig(**bad)
