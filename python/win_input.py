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
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x1000
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

INPUT_MOUSE = 0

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


class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_void_p),
    ]


class INPUT(ctypes.Structure):
    class _INPUTUNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT)]

    _anonymous_ = ("u",)
    _fields_ = [("type", ctypes.c_ulong), ("u", _INPUTUNION)]


class SendInputMouse:
    """Mouse output through user32!SendInput, in virtual-desktop coordinates.

    pyautogui maps the primary monitor only. MOUSEEVENTF_ABSOLUTE with
    MOUSEEVENTF_VIRTUALDESK maps 0..65535 across the whole virtual desktop, so
    one gesture covers every monitor, including ones left of or above the
    primary. Coordinates handed in are relative to the virtual desktop's
    top-left corner, matching size() and position().
    """

    def __init__(self, user32=None, metrics=None):
        if user32 is None:
            if not IS_WINDOWS:
                raise RuntimeError(
                    "This program controls the Windows mouse and must run on Windows."
                )
            enable_dpi_awareness()
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.SendInput.argtypes = [
                ctypes.c_uint, ctypes.POINTER(INPUT), ctypes.c_int
            ]
            user32.SendInput.restype = ctypes.c_uint
            user32.GetSystemMetrics.argtypes = [ctypes.c_int]
            user32.GetSystemMetrics.restype = ctypes.c_int
            user32.GetCursorPos.argtypes = [ctypes.POINTER(POINT)]
            user32.GetCursorPos.restype = ctypes.c_int
        self._user32 = user32

        if metrics is None:
            metrics = tuple(
                user32.GetSystemMetrics(i)
                for i in (
                    SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN,
                    SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN,
                )
            )
        self._vx, self._vy, self._vw, self._vh = (int(v) for v in metrics)
        if self._vw <= 1 or self._vh <= 1:
            raise ValueError("invalid virtual desktop metrics")

    def size(self) -> tuple[int, int]:
        return (self._vw, self._vh)

    def position(self) -> tuple[int, int]:
        point = POINT()
        if not self._user32.GetCursorPos(point):
            return (0, 0)
        return (int(point.x) - self._vx, int(point.y) - self._vy)

    @staticmethod
    def _normalise(value: int, extent: int) -> int:
        value = max(0, min(int(value), extent - 1))
        return int(round(value * 65535 / (extent - 1)))

    def _send(self, flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> int:
        events = (INPUT * 1)()
        events[0].type = INPUT_MOUSE
        events[0].mi = MOUSEINPUT(
            int(dx), int(dy), int(data) & 0xFFFFFFFF, int(flags), 0, None
        )
        return int(self._user32.SendInput(1, events, ctypes.sizeof(INPUT)))

    def move(self, x: int, y: int) -> None:
        self._send(
            MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            self._normalise(x, self._vw),
            self._normalise(y, self._vh),
        )

    def down(self) -> None:
        self._send(MOUSEEVENTF_LEFTDOWN)

    def up(self) -> None:
        self._send(MOUSEEVENTF_LEFTUP)

    def click(self) -> None:
        self._send(MOUSEEVENTF_LEFTDOWN)
        self._send(MOUSEEVENTF_LEFTUP)

    def right_click(self) -> None:
        self._send(MOUSEEVENTF_RIGHTDOWN)
        self._send(MOUSEEVENTF_RIGHTUP)

    def scroll(self, units: int) -> None:
        self._send(MOUSEEVENTF_WHEEL, data=int(units))

    def hscroll(self, direction: str, ticks: int = 1, notches_per_tick: int = 2) -> None:
        if direction == "RIGHT":
            delta = WHEEL_DELTA * notches_per_tick * ticks
        elif direction == "LEFT":
            delta = -WHEEL_DELTA * notches_per_tick * ticks
        else:
            return
        self._send(MOUSEEVENTF_HWHEEL, data=delta)


def create_mouse(backend: str = "pyautogui"):
    """Pick the mouse backend named on the command line."""
    if backend == "pyautogui":
        return WindowsMouse()
    if backend == "sendinput":
        return SendInputMouse()
    raise ValueError(f"unknown mouse backend: {backend}")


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
