"""Host-independent tests for the revised six-command Windows sender."""

import ctypes
import os
from pathlib import Path
import sys

import pytest

PYTHON_DIR = Path(__file__).resolve().parents[1] / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from shortcut_controller import (  # noqa: E402
    INPUT_KEYBOARD,
    KEYEVENTF_KEYUP,
    SHORTCUT_KEYS,
    ShortcutController,
    WindowsShortcutSender,
    _INPUT,
    VK_DOWN,
    VK_E,
    VK_L,
    VK_LWIN,
    VK_SHIFT,
    VK_S,
    VK_TAB,
    VK_UP,
)


EXPECTED = {
    "TASK_VIEW": (VK_LWIN, VK_TAB),
    "MINIMIZE_ACTIVE": (VK_LWIN, VK_DOWN),
    "MAXIMIZE_ACTIVE": (VK_LWIN, VK_UP),
    "FILE_EXPLORER": (VK_LWIN, VK_E),
    "SNIPPING_TOOL": (VK_LWIN, VK_SHIFT, VK_S),
    "LOCK_SCREEN": (VK_LWIN, VK_L),
}


class RecordingSender:
    def __init__(self):
        self.calls = []

    def send(self, keys):
        self.calls.append(tuple(keys))


class FakeUser32:
    def __init__(self, results=()):
        self.results = list(results)
        self.calls = []

    def SendInput(self, count, events, size):
        recorded = [
            (events[i].type, events[i].ki.wVk, events[i].ki.dwFlags)
            for i in range(count)
        ]
        self.calls.append((count, size, recorded))
        return self.results.pop(0) if self.results else count


def test_whitelist_contains_exactly_the_six_requested_chords():
    assert SHORTCUT_KEYS == EXPECTED


def test_controller_dispatches_each_whitelisted_command_once():
    sender = RecordingSender()
    controller = ShortcutController(sender=sender)
    for name, chord in EXPECTED.items():
        controller.execute(name)
    assert sender.calls == list(EXPECTED.values())


@pytest.mark.parametrize("command", ["", "UNKNOWN", "rm -rf"])
def test_unknown_command_is_rejected_without_creating_sender(monkeypatch, command):
    def unexpected_sender():
        raise AssertionError("sender must not be created for an unknown command")

    import shortcut_controller
    monkeypatch.setattr(shortcut_controller, "WindowsShortcutSender", unexpected_sender)
    with pytest.raises(ValueError):
        ShortcutController().execute(command)


@pytest.mark.parametrize("chord", [(), (0,), (0xFF,), (-1,), (VK_LWIN, VK_LWIN)])
def test_invalid_chords_are_rejected_without_sending(chord):
    fake = FakeUser32()
    with pytest.raises(ValueError):
        WindowsShortcutSender(user32=fake).send(chord)
    assert fake.calls == []


def test_sendinput_uses_keydown_order_and_reverse_keyup_order():
    fake = FakeUser32()
    WindowsShortcutSender(user32=fake).send(EXPECTED["LOCK_SCREEN"])
    count, _size, events = fake.calls[0]
    assert count == 4
    assert [event[0] for event in events] == [INPUT_KEYBOARD] * 4
    assert [event[1] for event in events] == [VK_LWIN, VK_L, VK_L, VK_LWIN]
    assert [event[2] for event in events] == [0, 0, KEYEVENTF_KEYUP, KEYEVENTF_KEYUP]


def test_partial_send_attempts_cleanup_and_reports_failed_key_release():
    fake = FakeUser32(results=(1, 0))
    with pytest.raises(OSError, match="key release also failed"):
        WindowsShortcutSender(user32=fake).send(EXPECTED["FILE_EXPLORER"])
    assert len(fake.calls) == 2


def test_partial_send_with_successful_cleanup_does_not_claim_key_is_stuck():
    fake = FakeUser32(results=(1, 2))
    with pytest.raises(OSError) as error:
        WindowsShortcutSender(user32=fake).send(EXPECTED["FILE_EXPLORER"])
    assert "key release also failed" not in str(error.value)
    assert len(fake.calls) == 2


@pytest.mark.skipif(os.name != "nt", reason="Windows INPUT ABI check must run on Windows")
def test_input_structure_matches_native_windows_size():
    expected = 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28
    assert ctypes.sizeof(_INPUT) == expected
