"""Restore minimized Windows application windows in most-recently-used order.

The foreground history is sampled by the main camera loop. Windows are
selected from that history, with EnumWindows' current top-to-bottom window
order as a fallback for windows that were already minimized when this process
started.
"""

from __future__ import annotations

import ctypes
import os
from ctypes import wintypes

# GetWindow flags / extended styles.
GW_OWNER = 4
GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_APPWINDOW = 0x00040000

# ShowWindow commands.
SW_RESTORE = 9
SW_MAXIMIZE = 3
SW_MINIMIZE = 6


def _handle_value(handle) -> int:
    """Normalize an HWND-like ctypes value to a plain integer."""
    if hasattr(handle, "value"):
        handle = handle.value
    return int(handle or 0)


class _Win32WindowApi:
    """Small, typed Win32 adapter kept separate for deterministic unit tests."""

    def __init__(self, user32=None):
        if user32 is None:
            if os.name != "nt":
                raise RuntimeError("Minimized-window cycling requires Windows.")
            user32 = ctypes.WinDLL("user32", use_last_error=True)

        self._user32 = user32
        self._configure_signatures()

    def _configure_signatures(self):
        user32 = self._user32
        self._enum_callback_type = ctypes.WINFUNCTYPE(
            wintypes.BOOL, wintypes.HWND, wintypes.LPARAM
        )
        user32.EnumWindows.argtypes = [self._enum_callback_type, wintypes.LPARAM]
        user32.EnumWindows.restype = wintypes.BOOL
        user32.GetForegroundWindow.argtypes = []
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsWindow.restype = wintypes.BOOL
        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.IsWindowVisible.restype = wintypes.BOOL
        user32.IsIconic.argtypes = [wintypes.HWND]
        user32.IsIconic.restype = wintypes.BOOL
        user32.IsZoomed.argtypes = [wintypes.HWND]
        user32.IsZoomed.restype = wintypes.BOOL
        user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
        user32.GetWindow.restype = wintypes.HWND
        user32.GetWindowThreadProcessId.argtypes = [
            wintypes.HWND, ctypes.POINTER(wintypes.DWORD)
        ]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.ShowWindow.restype = wintypes.BOOL

        get_window_long = getattr(user32, "GetWindowLongPtrW", None)
        if get_window_long is not None:
            get_window_long.argtypes = [wintypes.HWND, ctypes.c_int]
            get_window_long.restype = ctypes.c_ssize_t
        else:  # 32-bit Windows
            get_window_long = user32.GetWindowLongW
            get_window_long.argtypes = [wintypes.HWND, ctypes.c_int]
            get_window_long.restype = ctypes.c_long
        self._get_window_long = get_window_long

    def enumerate_windows(self) -> list[int]:
        """Return top-level HWNDs in the order supplied by EnumWindows."""
        windows: list[int] = []
        def collect(hwnd, _lparam):
            value = _handle_value(hwnd)
            if value:
                windows.append(value)
            return True

        callback = self._enum_callback_type(collect)
        if not self._user32.EnumWindows(callback, 0):
            error = ctypes.get_last_error()
            raise OSError(error, "EnumWindows failed while listing top-level windows")
        return windows

    def foreground_window(self) -> int:
        return _handle_value(self._user32.GetForegroundWindow())

    def is_window(self, hwnd: int) -> bool:
        return bool(self._user32.IsWindow(hwnd))

    def is_visible(self, hwnd: int) -> bool:
        return bool(self._user32.IsWindowVisible(hwnd))

    def is_minimized(self, hwnd: int) -> bool:
        return bool(self._user32.IsIconic(hwnd))

    def process_id(self, hwnd: int) -> int:
        pid = wintypes.DWORD()
        self._user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return int(pid.value)

    def owner(self, hwnd: int) -> int:
        return _handle_value(self._user32.GetWindow(hwnd, GW_OWNER))

    def extended_style(self, hwnd: int) -> int:
        return int(self._get_window_long(hwnd, GWL_EXSTYLE))

    def restore_and_maximize(self, hwnd: int) -> bool:
        """Ask Windows to restore then maximize the selected application window."""
        if not self.is_window(hwnd) or not self.is_minimized(hwnd):
            return False

        # SW_RESTORE activates and restores the minimized window. SW_MAXIMIZE
        # then explicitly requests the maximized state, even if the window was
        # originally minimized from a normal (not maximized) state.
        self._user32.ShowWindow(hwnd, SW_RESTORE)
        if not self.is_window(hwnd) or self.is_minimized(hwnd):
            return False
        self._user32.ShowWindow(hwnd, SW_MAXIMIZE)
        return (
            self.is_window(hwnd)
            and not self.is_minimized(hwnd)
            and bool(self._user32.IsZoomed(hwnd))
        )

    def minimize_foreground(self) -> bool:
        """Minimize the active external application window in one operation."""
        hwnd = self.foreground_window()
        if not hwnd or not self.is_window(hwnd) or not self.is_visible(hwnd):
            return False
        self._user32.ShowWindow(hwnd, SW_MINIMIZE)
        return self.is_window(hwnd) and self.is_minimized(hwnd)


class WindowsWindowCycler:
    """Choose the most recently used minimized top-level application window."""

    def __init__(self, api=None, own_pid=None, history_limit=512):
        self._api = api if api is not None else _Win32WindowApi()
        self._own_pid = os.getpid() if own_pid is None else int(own_pid)
        self._history_limit = max(1, int(history_limit))
        self._mru: list[int] = []
        self._last_foreground: int | None = None

    @property
    def recent_windows(self) -> tuple[int, ...]:
        """Foreground window handles, newest first (mainly useful for tests)."""
        return tuple(self._mru)

    def observe_foreground(self) -> None:
        """Record the current external foreground application window.

        The app calls this from its frame loop, so real user activation order is
        remembered while the gesture controller is running. Its own OpenCV
        preview window is excluded by process ID.
        """
        foreground = _handle_value(self._api.foreground_window())
        if foreground == self._last_foreground:
            return
        self._last_foreground = foreground
        hwnd = self._root_application_window(foreground) if foreground else 0

        if not hwnd or not self._eligible(hwnd, require_minimized=False):
            self._prune_history()
            return

        if hwnd in self._mru:
            self._mru.remove(hwnd)
        self._mru.insert(0, hwnd)
        del self._mru[self._history_limit:]
        self._prune_history()

    def _root_application_window(self, hwnd: int) -> int:
        """Map an ordinary owned dialog to its top-level application owner."""
        seen = {hwnd}
        while hwnd and self._api.is_window(hwnd):
            style = self._api.extended_style(hwnd)
            if style & WS_EX_APPWINDOW:
                return hwnd
            owner = self._api.owner(hwnd)
            if not owner or owner in seen or not self._api.is_window(owner):
                return hwnd
            seen.add(owner)
            hwnd = owner
        return hwnd

    def _eligible(self, hwnd: int, require_minimized: bool) -> bool:
        api = self._api
        if not api.is_window(hwnd) or not api.is_visible(hwnd):
            return False
        if api.process_id(hwnd) == self._own_pid:
            return False

        style = api.extended_style(hwnd)
        if style & WS_EX_TOOLWINDOW:
            return False
        # Owned utility/dialog windows are not independent application windows
        # unless the application explicitly gives them a taskbar button.
        if api.owner(hwnd) and not (style & WS_EX_APPWINDOW):
            return False
        return not require_minimized or api.is_minimized(hwnd)

    def _prune_history(self) -> None:
        # IsWindow is enough here. Full task-window eligibility is checked on
        # demand when candidates are enumerated, not on every camera frame.
        self._mru = [hwnd for hwnd in self._mru if self._api.is_window(hwnd)]

    def minimized_windows(self) -> tuple[int, ...]:
        """Return minimized app windows in last-used order.

        Foreground history is authoritative for windows observed since startup.
        Windows that were already minimized before tracking began are appended
        in EnumWindows order, which follows the desktop's current window stack.
        """
        candidates = [
            hwnd for hwnd in self._api.enumerate_windows()
            if self._eligible(hwnd, require_minimized=True)
        ]
        candidate_set = set(candidates)
        ordered = [hwnd for hwnd in self._mru if hwnd in candidate_set]
        ordered_set = set(ordered)
        ordered.extend(hwnd for hwnd in candidates if hwnd not in ordered_set)
        return tuple(ordered)

    def maximize_next_minimized(self) -> int | None:
        """Restore and maximize the newest still-minimized application window.

        Return ``None`` only when no minimized application window is available.
        If candidates exist but Windows refuses every restore, raise rather
        than sending Win+Up to an unrelated foreground window.
        """
        attempted = False
        for hwnd in self.minimized_windows():
            # Re-check immediately before acting: a user may have restored or
            # closed the window between enumeration and this call.
            if not self._eligible(hwnd, require_minimized=True):
                continue
            attempted = True
            if self._api.restore_and_maximize(hwnd):
                return hwnd
        if attempted:
            raise OSError("Windows could not restore any minimized application window")
        return None

    def minimize_foreground(self) -> bool:
        """Minimize the current external app window without Win+Down state cycling."""
        hwnd = _handle_value(self._api.foreground_window())
        if not hwnd or not self._eligible(hwnd, require_minimized=False):
            return False
        minimize = getattr(self._api, "minimize_foreground", None)
        if minimize is None:
            raise RuntimeError("Window API does not support direct minimization")
        return bool(minimize())
