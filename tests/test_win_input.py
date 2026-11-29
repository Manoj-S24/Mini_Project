"""Tests for the Windows adapter that run on any OS (no real input is sent)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import win_input  # noqa: E402
from win_input import PAUSE_CHORD, STOP_CHORD, Hotkeys  # noqa: E402


class Keys:
    def __init__(self):
        self.down = set()

    def __call__(self, vk):
        return vk in self.down


def test_hotkey_fires_once_per_press_and_needs_the_whole_chord():
    keys = Keys()
    hot = Hotkeys(key_down=keys)

    assert hot.poll() == []
    keys.down = {STOP_CHORD[0], STOP_CHORD[1]}            # chord incomplete
    assert hot.poll() == []
    keys.down = set(STOP_CHORD)
    assert hot.poll() == ["stop"]
    assert hot.poll() == []                               # still held: no repeat
    keys.down = set()
    assert hot.poll() == []
    keys.down = set(STOP_CHORD)
    assert hot.poll() == ["stop"]                         # new press fires again


def test_pause_chord_is_independent_of_stop():
    keys = Keys()
    hot = Hotkeys(key_down=keys)
    keys.down = set(PAUSE_CHORD)
    assert hot.poll() == ["pause"]


def test_chords_do_not_clash_with_plain_typing():
    assert len(STOP_CHORD) == 3 and len(PAUSE_CHORD) == 3
    assert STOP_CHORD != PAUSE_CHORD


@pytest.mark.skipif(win_input.IS_WINDOWS, reason="non-Windows behaviour")
def test_not_windows_is_reported_clearly():
    with pytest.raises(RuntimeError, match="Windows"):
        win_input.WindowsMouse()
    assert win_input.enable_dpi_awareness() is False
    assert Hotkeys().poll() == []                         # default key reader is inert
