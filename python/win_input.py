"""Windows platform adapter: mouse output and global hotkeys.

This is the only module that talks to the operating system's input APIs
(the project plan's "platform adapter"). Everything else (tracking, gestures,
the click/drag state machine) is platform independent and testable.

Notes for Windows users:
  * Windows blocks a normal program from sending input to windows that run
    "as administrator" (UIPI). To point inside an elevated window, start this
    program from an elevated terminal too.
  * Emergency stops: the Ctrl+Alt+Q hotkey, the Q key in the camera window,
    Ctrl+C in the terminal, or (PyAutoGUI fail-safe) pushing the real mouse
    into the top-left screen corner.
"""

from __future__ import annotations

import ctypes
import os

IS_WINDOWS = os.name == "nt"

WHEEL_DELTA = 120
MOUSEEVENTF_HWHEEL = 0x1000

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
TOKEN_QUERY = 0x0008
TOKEN_ELEVATION = 20

VK_CONTROL = 0x11
VK_MENU = 0x12  # Alt
VK_P = 0x50
VK_Q = 0x51

# Global chords, polled every frame (work even when the camera window has no
# focus). AltGr on some keyboard layouts counts as Ctrl+Alt: change the chord
# here if that layout types characters with these letters.
STOP_CHORD = (VK_CONTROL, VK_MENU, VK_Q)
PAUSE_CHORD = (VK_CONTROL, VK_MENU, VK_P)


def enable_dpi_awareness() -> bool:
    """Make screen coordinates real pixels on 125% / 150% scaled displays.

    Must run before the first pyautogui import: pyautogui calls the older
    SetProcessDPIAware() at import time, after which this call is refused.
    """
    if not IS_WINDOWS:
        return False

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return True
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
            return True
        except Exception:
            return False


def _default_key_down():
    if not IS_WINDOWS:
        return lambda vk: False

    get_state = ctypes.windll.user32.GetAsyncKeyState
    get_state.argtypes = [ctypes.c_int]
    get_state.restype = ctypes.c_short

    # Most significant bit set (negative SHORT) = key currently down.
    return lambda vk: get_state(vk) < 0


class Hotkeys:
    """Edge-triggered global chords: poll() returns the chords pressed since
    the previous call (a held chord fires once)."""

    def __init__(self, key_down=None, stop=STOP_CHORD, pause=PAUSE_CHORD):
        self._key_down = key_down if key_down is not None else _default_key_down()
        self._chords = {"stop": tuple(stop), "pause": tuple(pause)}
        self._held = {name: False for name in self._chords}

    def poll(self) -> list[str]:
        events = []
        for name, chord in self._chords.items():
            down = all(self._key_down(vk) for vk in chord)
            if down and not self._held[name]:
                events.append(name)
            self._held[name] = down
        return events


class _TokenElevation(ctypes.Structure):
    _fields_ = [("TokenIsElevated", ctypes.c_uint32)]


class _WindowsApi:
    """argtypes-checked wrappers for the elevation queries (Windows only)."""

    def __init__(self):
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)

        self._user32.GetForegroundWindow.restype = ctypes.c_void_p
        self._user32.GetWindowThreadProcessId.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)
        ]
        self._kernel32.OpenProcess.argtypes = [
            ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32
        ]
        self._kernel32.OpenProcess.restype = ctypes.c_void_p
        self._kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        self._advapi32.OpenProcessToken.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)
        ]
        self._advapi32.GetTokenInformation.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
        ]

    def foreground_window(self) -> int:
        return int(self._user32.GetForegroundWindow() or 0)

    def window_pid(self, hwnd) -> int:
        pid = ctypes.c_uint32(0)
        self._user32.GetWindowThreadProcessId(
            ctypes.c_void_p(hwnd), ctypes.byref(pid)
        )
        return int(pid.value)

    def process_is_elevated(self, pid: int) -> bool:
        process = self._kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid)
        )
        if not process:
            raise OSError("OpenProcess failed")
        try:
            token = ctypes.c_void_p()
            if not self._advapi32.OpenProcessToken(
                process, TOKEN_QUERY, ctypes.byref(token)
            ):
                raise OSError("OpenProcessToken failed")
            try:
                info = _TokenElevation()
                returned = ctypes.c_uint32(0)
                if not self._advapi32.GetTokenInformation(
                    token, TOKEN_ELEVATION, ctypes.byref(info),
                    ctypes.sizeof(info), ctypes.byref(returned),
                ):
                    raise OSError("GetTokenInformation failed")
                return bool(info.TokenIsElevated)
            finally:
                self._kernel32.CloseHandle(token)
        finally:
            self._kernel32.CloseHandle(process)


def foreground_is_elevated(api=None) -> bool:
    """True when the foreground window runs elevated and we do not.

    Windows silently drops SendInput aimed at a higher-integrity window
    (UIPI), so the click appears to do nothing. This check is best effort and
    must never raise: an unknown answer is reported as "not elevated" so a
    failing process query can never take down the pointer loop.

    `api` is injectable for tests; it needs foreground_window(), window_pid()
    and process_is_elevated(pid).
    """
    if api is None:
        if not IS_WINDOWS:
            return False
        try:
            api = _WindowsApi()
        except Exception:
            return False

    try:
        hwnd = api.foreground_window()
        if not hwnd:
            return False
        pid = api.window_pid(hwnd)
        if not pid:
            return False
        if not api.process_is_elevated(pid):
            return False
        try:
            return not api.process_is_elevated(os.getpid())
        except Exception:
            return True
    except Exception:
        return False


class WindowsMouse:
    """Mouse output for the pointer controller (PyAutoGUI + Win32 wheel)."""

    def __init__(self):
        if not IS_WINDOWS:
            raise RuntimeError(
                "This program controls the Windows mouse and must run on Windows."
            )

        enable_dpi_awareness()  # before importing pyautogui

        import pyautogui

        # pyautogui sleeps 0.1 s after every call by default (~10 updates/s).
        pyautogui.PAUSE = 0
        self._pg = pyautogui

        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._user32.mouse_event.argtypes = [
            ctypes.c_uint,    # dwFlags
            ctypes.c_int,     # dx
            ctypes.c_int,     # dy
            ctypes.c_uint,    # dwData
            ctypes.c_size_t,  # dwExtraInfo
        ]
        self._user32.mouse_event.restype = None

        size = pyautogui.size()
        self._size = (int(size.width), int(size.height))

    def size(self) -> tuple[int, int]:
        return self._size

    def position(self) -> tuple[int, int]:
        pos = self._pg.position()
        return (int(pos[0]), int(pos[1]))

    def move(self, x: int, y: int) -> None:
        self._pg.moveTo(x, y)

    def down(self) -> None:
        self._pg.mouseDown(button="left")

    def up(self) -> None:
        self._pg.mouseUp(button="left")

    def click(self) -> None:
        self._pg.click(button="left")

    def right_click(self) -> None:
        self._pg.click(button="right")

    def scroll(self, units: int) -> None:
        """Vertical wheel; positive = up (WHEEL_DELTA = 120 per notch)."""
        self._pg.scroll(units)

    def hscroll(self, direction: str, ticks: int = 1, notches_per_tick: int = 2) -> None:
        """Horizontal wheel event for "LEFT" / "RIGHT"."""
        if direction == "RIGHT":
            delta = WHEEL_DELTA * notches_per_tick * ticks
        elif direction == "LEFT":
            delta = -WHEEL_DELTA * notches_per_tick * ticks
        else:
            return

        # mouse_event wants a DWORD: convert the signed delta.
        self._user32.mouse_event(MOUSEEVENTF_HWHEEL, 0, 0, ctypes.c_uint(delta).value, 0)
