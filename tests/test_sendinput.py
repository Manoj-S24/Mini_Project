"""SendInput mouse backend: absolute, virtual-desktop coordinates (3a).

The fake user32 records the INPUT structures instead of moving the real
cursor, so these tests run on any OS and never touch the user's desktop.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import win_input  # noqa: E402


class FakeUser32:
    def __init__(self, metrics=(0, 0, 1920, 1080), position=(10, 20)):
        self.metrics = metrics
        self.position = position
        self.sent = []

    def GetSystemMetrics(self, index):
        return self.metrics[{76: 0, 77: 1, 78: 2, 79: 3}[index]]

    def GetCursorPos(self, point):
        point.x, point.y = self.position
        return 1

    def SendInput(self, count, events, size):
        for i in range(count):
            self.sent.append(events[i].mi)
        return count


def make_mouse(metrics=(0, 0, 1920, 1080)):
    api = FakeUser32(metrics=metrics)
    return win_input.SendInputMouse(user32=api), api


def test_size_is_the_virtual_desktop():
    mouse, _ = make_mouse((-1920, 0, 3840, 1080))
    assert mouse.size() == (3840, 1080)


def test_move_uses_absolute_virtual_desktop_coordinates():
    mouse, api = make_mouse((-1920, 0, 3840, 1080))

    mouse.move(0, 0)                             # top-left of the virtual desk
    assert api.sent[0].dwFlags & win_input.MOUSEEVENTF_MOVE
    assert api.sent[0].dwFlags & win_input.MOUSEEVENTF_ABSOLUTE
    assert api.sent[0].dwFlags & win_input.MOUSEEVENTF_VIRTUALDESK
    assert (api.sent[0].dx, api.sent[0].dy) == (0, 0)

    mouse.move(3839, 1079)                       # bottom-right of the virtual desk
    assert (api.sent[1].dx, api.sent[1].dy) == (65535, 65535)

    mouse.move(1920, 540)                        # the seam between two monitors
    assert 32000 < api.sent[2].dx < 33600
    assert 32000 < api.sent[2].dy < 33600


def test_move_clamps_to_the_virtual_desktop():
    mouse, api = make_mouse((0, 0, 1920, 1080))
    mouse.move(-500, 5000)
    assert (api.sent[0].dx, api.sent[0].dy) == (0, 65535)


def test_buttons_send_press_and_release_pairs():
    mouse, api = make_mouse()
    mouse.click()
    mouse.right_click()
    mouse.down()
    mouse.up()
    flags = [event.dwFlags for event in api.sent]
    assert flags == [
        win_input.MOUSEEVENTF_LEFTDOWN, win_input.MOUSEEVENTF_LEFTUP,
        win_input.MOUSEEVENTF_RIGHTDOWN, win_input.MOUSEEVENTF_RIGHTUP,
        win_input.MOUSEEVENTF_LEFTDOWN, win_input.MOUSEEVENTF_LEFTUP,
    ]


def test_wheels_carry_the_signed_notch_delta():
    mouse, api = make_mouse()
    mouse.scroll(240)
    mouse.hscroll("LEFT", ticks=1)
    mouse.hscroll("RIGHT", ticks=1)
    mouse.hscroll("NONE")
    assert [event.dwFlags for event in api.sent] == [
        win_input.MOUSEEVENTF_WHEEL,
        win_input.MOUSEEVENTF_HWHEEL,
        win_input.MOUSEEVENTF_HWHEEL,
    ]
    assert api.sent[0].mouseData == 240
    assert api.sent[1].mouseData == (-240) & 0xFFFFFFFF
    assert api.sent[2].mouseData == 240


def test_position_reads_the_real_cursor():
    api = FakeUser32(metrics=(-1920, 0, 3840, 1080), position=(-1900, 100))
    mouse = win_input.SendInputMouse(user32=api)
    assert mouse.position() == (20, 100)         # relative to the virtual desk


def test_factory_rejects_an_unknown_backend():
    with pytest.raises(ValueError):
        win_input.create_mouse("trackpad")
