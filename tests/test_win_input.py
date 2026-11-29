"""Tests for the Windows adapter that run on any OS (no real input is sent)."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import win_input  # noqa: E402
from win_input import PAUSE_CHORD, STOP_CHORD, Hotkeys, foreground_is_elevated  # noqa: E402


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


class FakeWinApi:
    """Stands in for the user32/kernel32/advapi32 calls (no real OS calls)."""

    def __init__(self, hwnd=123, pid=456, target_elevated=True,
                 own_elevated=False, fail=None):
        self.hwnd = hwnd
        self.pid = pid
        self.target_elevated = target_elevated
        self.own_elevated = own_elevated
        self.fail = fail

    def foreground_window(self):
        if self.fail == "foreground":
            raise OSError("GetForegroundWindow failed")
        return self.hwnd

    def window_pid(self, hwnd):
        if self.fail == "pid":
            raise OSError("GetWindowThreadProcessId failed")
        return self.pid

    def process_is_elevated(self, pid):
        if self.fail == "token":
            raise OSError("OpenProcessToken failed")
        return self.own_elevated if pid == os.getpid() else self.target_elevated


def test_elevated_foreground_window_is_reported():
    assert foreground_is_elevated(api=FakeWinApi(target_elevated=True, own_elevated=False))


def test_normal_foreground_window_is_not_reported():
    assert not foreground_is_elevated(api=FakeWinApi(target_elevated=False))


def test_no_foreground_window_is_not_reported():
    assert not foreground_is_elevated(api=FakeWinApi(hwnd=0))
    assert not foreground_is_elevated(api=FakeWinApi(pid=0))


def test_running_elevated_ourselves_needs_no_warning():
    # UIPI only blocks a lower-integrity sender: if we are elevated too, a click
    # into an elevated window works.
    assert not foreground_is_elevated(api=FakeWinApi(target_elevated=True, own_elevated=True))


@pytest.mark.parametrize("fail", ["foreground", "pid", "token"])
def test_elevation_check_never_crashes(fail):
    assert foreground_is_elevated(api=FakeWinApi(fail=fail)) is False


def test_elevation_check_returns_false_without_windows_apis():
    class Broken:
        def foreground_window(self):
            raise RuntimeError("no user32")

    assert foreground_is_elevated(api=Broken()) is False
