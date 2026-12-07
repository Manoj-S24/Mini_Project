"""Host-independent tests for MRU cycling of minimized top-level windows."""

from pathlib import Path
import sys

import pytest

PYTHON_DIR = Path(__file__).resolve().parents[1] / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from shortcut_controller import SHORTCUT_KEYS, ShortcutController  # noqa: E402
from window_cycler import (  # noqa: E402
    SW_MINIMIZE,
    WS_EX_APPWINDOW,
    WS_EX_TOOLWINDOW,
    _Win32WindowApi,
    WindowsWindowCycler,
)


class FakeWindowApi:
    def __init__(self, windows):
        self.windows = list(windows)  # EnumWindows order (front to back)
        self.state = {
            hwnd: {
                "exists": True,
                "visible": True,
                "minimized": True,
                "pid": 1000 + hwnd,
                "owner": 0,
                "style": 0,
                "maximized": False,
            }
            for hwnd in windows
        }
        self.foreground = windows[0] if windows else 0
        self.restore_calls = []

    def enumerate_windows(self):
        return list(self.windows)

    def foreground_window(self):
        return self.foreground

    def is_window(self, hwnd):
        return self.state.get(hwnd, {}).get("exists", False)

    def is_visible(self, hwnd):
        return self.state.get(hwnd, {}).get("visible", False)

    def is_minimized(self, hwnd):
        return self.state.get(hwnd, {}).get("minimized", False)

    def process_id(self, hwnd):
        return self.state[hwnd]["pid"]

    def owner(self, hwnd):
        return self.state[hwnd]["owner"]

    def extended_style(self, hwnd):
        return self.state[hwnd]["style"]

    def restore_and_maximize(self, hwnd):
        self.restore_calls.append(hwnd)
        if not self.is_window(hwnd) or not self.is_minimized(hwnd):
            return False
        self.state[hwnd]["minimized"] = False
        self.state[hwnd]["maximized"] = True
        self.foreground = hwnd
        # Activation moves the selected application to the front of the stack.
        self.windows.remove(hwnd)
        self.windows.insert(0, hwnd)
        return True

    def minimize_foreground(self):
        hwnd = self.foreground
        if not self.is_window(hwnd) or not self.is_visible(hwnd):
            return False
        self.state[hwnd]["minimized"] = True
        self.state[hwnd]["maximized"] = False
        return True


def test_cycles_every_minimized_window_in_observed_mru_order():
    api = FakeWindowApi([11, 22, 33])
    cycler = WindowsWindowCycler(api=api, own_pid=999)

    # Simulate the user's actual foreground sequence. Newest activation first
    # must win even if the enumeration/Z-order fallback is different.
    api.foreground = 22
    cycler.observe_foreground()
    api.foreground = 33
    cycler.observe_foreground()
    api.foreground = 11
    cycler.observe_foreground()

    assert cycler.recent_windows == (11, 33, 22)
    assert cycler.minimized_windows() == (11, 33, 22)

    assert cycler.maximize_next_minimized() == 11
    assert api.state[11]["maximized"] is True
    assert api.state[11]["minimized"] is False

    # The restored first window is no longer a candidate. Observe its new
    # activation and continue through the remaining minimized windows.
    cycler.observe_foreground()
    assert cycler.maximize_next_minimized() == 33
    cycler.observe_foreground()
    assert cycler.maximize_next_minimized() == 22
    assert api.restore_calls == [11, 33, 22]
    assert cycler.maximize_next_minimized() is None


def test_unobserved_minimized_windows_use_enumeration_order_as_fallback():
    api = FakeWindowApi([7, 8, 9])
    cycler = WindowsWindowCycler(api=api, own_pid=999)

    assert cycler.minimized_windows() == (7, 8, 9)
    assert cycler.maximize_next_minimized() == 7
    assert cycler.maximize_next_minimized() == 8
    assert cycler.maximize_next_minimized() == 9


def test_observed_foreground_updates_history_to_most_recent_first():
    api = FakeWindowApi([1, 2, 3])
    cycler = WindowsWindowCycler(api=api, own_pid=999)

    for hwnd in (2, 1, 3, 2):
        api.foreground = hwnd
        cycler.observe_foreground()

    assert cycler.recent_windows == (2, 3, 1)


def test_own_process_windows_are_not_added_to_mru_or_minimized_candidates():
    api = FakeWindowApi([1, 2])
    api.state[1]["pid"] = 999
    cycler = WindowsWindowCycler(api=api, own_pid=999)

    api.foreground = 1
    cycler.observe_foreground()
    assert cycler.recent_windows == ()
    assert cycler.minimized_windows() == (2,)


def test_hidden_tool_and_owned_utility_windows_are_filtered():
    api = FakeWindowApi([1, 2, 3, 4, 5])
    api.state[1]["visible"] = False
    api.state[2]["style"] = WS_EX_TOOLWINDOW
    api.state[3]["owner"] = 99
    api.state[4]["owner"] = 99
    api.state[4]["style"] = WS_EX_APPWINDOW
    api.state[5]["pid"] = 999
    cycler = WindowsWindowCycler(api=api, own_pid=999)

    assert cycler.minimized_windows() == (4,)


def test_closed_windows_are_pruned_from_mru_history():
    api = FakeWindowApi([1, 2])
    cycler = WindowsWindowCycler(api=api, own_pid=999)
    api.foreground = 1
    cycler.observe_foreground()
    api.state[1]["exists"] = False
    api.foreground = 2
    cycler.observe_foreground()

    assert cycler.recent_windows == (2,)


def test_window_that_is_restored_by_the_user_is_skipped_on_next_cycle():
    api = FakeWindowApi([1, 2, 3])
    cycler = WindowsWindowCycler(api=api, own_pid=999)
    api.foreground = 1
    cycler.observe_foreground()
    api.foreground = 2
    cycler.observe_foreground()

    # The user manually restores window 2 before the gesture is executed.
    api.state[2]["minimized"] = False
    assert cycler.maximize_next_minimized() == 1
    assert api.restore_calls == [1]


def test_unmaximizable_window_is_skipped_in_favour_of_next_candidate():
    api = FakeWindowApi([1, 2])
    api.restore_and_maximize = lambda hwnd: False if hwnd == 1 else FakeWindowApi.restore_and_maximize(api, hwnd)
    cycler = WindowsWindowCycler(api=api, own_pid=999)

    assert cycler.maximize_next_minimized() == 2
    assert api.restore_calls == [2]


def test_window_cycle_history_has_a_bounded_size():
    api = FakeWindowApi(list(range(1, 20)))
    cycler = WindowsWindowCycler(api=api, own_pid=999, history_limit=5)

    for hwnd in range(1, 20):
        api.foreground = hwnd
        cycler.observe_foreground()

    assert len(cycler.recent_windows) == 5
    assert cycler.recent_windows == (19, 18, 17, 16, 15)


class RecordingKeyboardSender:
    def __init__(self):
        self.calls = []

    def send(self, keys):
        self.calls.append(tuple(keys))


class StubWindowCycler:
    def __init__(self, results):
        self.results = list(results)
        self.observed = 0
        self.calls = 0
        self.minimize_calls = 0

    def observe_foreground(self):
        self.observed += 1

    def maximize_next_minimized(self):
        self.calls += 1
        return self.results.pop(0) if self.results else None

    def minimize_foreground(self):
        self.minimize_calls += 1
        return True


def test_maximize_command_cycles_minimized_windows_and_does_nothing_when_empty():
    sender = RecordingKeyboardSender()
    cycler = StubWindowCycler([101, 202, None])
    controller = ShortcutController(sender=sender, window_cycler=cycler)

    controller.observe_foreground()
    controller.execute("MAXIMIZE_ACTIVE")
    controller.execute("MAXIMIZE_ACTIVE")
    controller.execute("MAXIMIZE_ACTIVE")

    assert cycler.observed == 1
    assert cycler.calls == 3
    # All three gestures are handled by the window cycler. An empty list must
    # not send Win+Up to an unrelated active window.
    assert sender.calls == []


def test_minimize_uses_direct_minimize_and_other_shortcuts_use_keyboard_sender():
    sender = RecordingKeyboardSender()
    cycler = StubWindowCycler([])
    controller = ShortcutController(sender=sender, window_cycler=cycler)

    controller.execute("MINIMIZE_ACTIVE")
    controller.execute("FILE_EXPLORER")

    assert sender.calls == [
        SHORTCUT_KEYS["FILE_EXPLORER"],
    ]
    assert cycler.calls == 0
    assert cycler.minimize_calls == 1


def test_minimize_command_calls_direct_window_minimize():
    api = FakeWindowApi([1, 2])
    api.foreground = 2
    cycler = WindowsWindowCycler(api=api, own_pid=999)
    sender = RecordingKeyboardSender()
    controller = ShortcutController(sender=sender, window_cycler=cycler)

    controller.execute("MINIMIZE_ACTIVE")

    assert api.state[2]["minimized"] is True
    assert api.state[2]["maximized"] is False
    assert api.state[1]["minimized"] is True
    assert sender.calls == []


def test_win32_adapter_uses_showwindow_sw_minimize_for_one_step_minimize():
    class FakeUser32:
        def __init__(self):
            self.show_calls = []
            self.minimized = False

        def GetForegroundWindow(self):
            return 55

        def IsWindow(self, hwnd):
            return hwnd == 55

        def IsWindowVisible(self, hwnd):
            return hwnd == 55

        def IsIconic(self, hwnd):
            return self.minimized

        def ShowWindow(self, hwnd, command):
            self.show_calls.append((hwnd, command))
            self.minimized = command == SW_MINIMIZE
            return 1

    api = _Win32WindowApi.__new__(_Win32WindowApi)
    api._user32 = FakeUser32()

    assert api.minimize_foreground() is True
    assert api._user32.show_calls == [(55, 6)]


def test_failed_minimized_window_restore_does_not_fallback_to_win_up():
    api = FakeWindowApi([1])
    api.restore_and_maximize = lambda hwnd: False
    cycler = WindowsWindowCycler(api=api, own_pid=999)
    sender = RecordingKeyboardSender()
    controller = ShortcutController(sender=sender, window_cycler=cycler)

    with pytest.raises(OSError, match="could not restore"):
        controller.execute("MAXIMIZE_ACTIVE")

    assert sender.calls == []



def test_owned_dialog_updates_mru_for_its_application_window():
    api = FakeWindowApi([10, 20, 12])
    api.state[12]["owner"] = 10
    api.state[12]["style"] = WS_EX_TOOLWINDOW
    cycler = WindowsWindowCycler(api=api, own_pid=999)

    api.foreground = 12  # active dialog owned by application window 10
    cycler.observe_foreground()

    assert cycler.recent_windows == (10,)
    assert cycler.minimized_windows() == (10, 20)
