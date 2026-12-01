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


_UP_NAMES = {}   # filled once the MOUSEEVENTF_* constants exist (below)


def _hscroll_delta(direction, ticks, notches_per_tick, units_per_tick):
    """Signed wheel units for a horizontal scroll, or None for no direction."""
    per_tick = WHEEL_DELTA * notches_per_tick if units_per_tick is None else int(units_per_tick)
    if direction == "RIGHT":
        return per_tick * ticks
    if direction == "LEFT":
        return -per_tick * ticks
    return None


_UP_NAMES.update({MOUSEEVENTF_LEFTUP: "left", MOUSEEVENTF_RIGHTUP: "right"})


class SendInputMouse:
    """Mouse output through user32!SendInput, in virtual-desktop coordinates.

    pyautogui maps the primary monitor only. MOUSEEVENTF_ABSOLUTE with
    MOUSEEVENTF_VIRTUALDESK maps 0..65535 across the whole virtual desktop, so
    one gesture covers every monitor, including ones left of or above the
    primary. Coordinates handed in are relative to the virtual desktop's
    top-left corner, matching size() and position().

    Every button method returns True only when Windows inserted every event, so
    the controller can tell a refused press or release from an accepted one.
    While a release is unresolved (buttons_held()), this adapter sends nothing
    that moves the pointer or presses a button: it only retries the release.
    """

    acknowledges_input = True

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

        # SendInput returns how many events Windows inserted. Anything less than
        # what was asked for is counted here (UIPI and a locked desktop reject
        # input without raising), and the main loop shows it in the overlay.
        self.failures = 0
        self.last_error = 0
        # Release events Windows refused: the button may still be held, so they
        # are remembered and retried (flag -> name, see buttons_held()).
        self._stuck: dict[int, str] = {}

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

    def _send_many(self, specs) -> int:
        """Insert several mouse events in one ordered SendInput call.

        specs: (flags, dx, dy, data) tuples. Returns the number inserted and
        counts a shortfall in self.failures.
        """
        count = len(specs)
        events = (INPUT * count)()
        for i, (flags, dx, dy, data) in enumerate(specs):
            events[i].type = INPUT_MOUSE
            events[i].mi = MOUSEINPUT(
                int(dx), int(dy), int(data) & 0xFFFFFFFF, int(flags), 0, None
            )
        inserted = int(self._user32.SendInput(count, events, ctypes.sizeof(INPUT)))
        if inserted != count:
            self.failures += 1
            try:
                self.last_error = ctypes.get_last_error()
            except Exception:
                self.last_error = 0
        return inserted

    def _send(self, flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> int:
        return self._send_many([(flags, dx, dy, data)])

    def _blocked_by_unresolved_release(self) -> bool:
        """Retry every refused release once; True while any is still refused.

        A button Windows may still consider held must not be dragged around by
        a later move, nor joined by a new press.
        """
        return bool(self._stuck) and not self.release_buttons()

    def move(self, x: int, y: int) -> bool:
        if self._blocked_by_unresolved_release():
            return False
        return self._send(
            MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            self._normalise(x, self._vw),
            self._normalise(y, self._vh),
        ) == 1

    def down(self) -> bool:
        if self._blocked_by_unresolved_release():
            return False
        return self._send(MOUSEEVENTF_LEFTDOWN) == 1

    def up(self) -> bool:
        if self._send(MOUSEEVENTF_LEFTUP) == 1:
            self._stuck.pop(MOUSEEVENTF_LEFTUP, None)
            return True
        self._stuck[MOUSEEVENTF_LEFTUP] = "left"
        return False

    RELEASE_RETRIES = 3

    def _press_release(self, down_flag: int, up_flag: int) -> bool:
        """Press and release in one ordered batch: nothing can slip between.

        If only the press went in, the release is sent on its own (a bounded
        number of tries) so a button is never left held. A release that still
        is not accepted is remembered in buttons_held() and retried by the next
        controller frame (release_buttons()). Returns True only when both events were inserted, and False
        without sending anything while an earlier release is still unresolved.
        """
        if self._blocked_by_unresolved_release():
            return False
        inserted = self._send_many([(down_flag, 0, 0, 0), (up_flag, 0, 0, 0)])
        if inserted == 1:
            for _ in range(self.RELEASE_RETRIES):
                if self._send_many([(up_flag, 0, 0, 0)]) == 1:
                    break
            else:
                self._stuck[up_flag] = _UP_NAMES[up_flag]
        return inserted == 2

    def buttons_held(self) -> set:
        """Names ("left", "right") whose release Windows has not accepted yet."""
        return set(self._stuck.values())

    def release_buttons(self) -> bool:
        """Try once to release every remembered button; True when none is left."""
        for flag in list(self._stuck):
            if self._send_many([(flag, 0, 0, 0)]) == 1:
                del self._stuck[flag]
        return not self._stuck

    def click(self) -> bool:
        return self._press_release(MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP)

    def right_click(self) -> bool:
        return self._press_release(MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP)

    def scroll(self, units: int) -> bool:
        """True when Windows inserted the wheel event (not that an app used it)."""
        return self._send(MOUSEEVENTF_WHEEL, data=int(units)) == 1

    def hscroll(self, direction: str, ticks: int = 1, notches_per_tick: int = 2,
                units_per_tick: int | None = None) -> bool | None:
        """Horizontal wheel. units_per_tick (wheel units, 120 = one notch)
        overrides notches_per_tick when given. None: no direction, nothing sent."""
        delta = _hscroll_delta(direction, ticks, notches_per_tick, units_per_tick)
        if delta is None:
            return None
        return self._send(MOUSEEVENTF_HWHEEL, data=delta) == 1


def create_mouse(backend: str = "pyautogui"):
    """Pick the mouse backend named on the command line."""
    if backend == "pyautogui":
        return WindowsMouse()
    if backend == "sendinput":
        return SendInputMouse()
    raise ValueError(f"unknown mouse backend: {backend}")


class WindowsMouse:
    """Mouse output for the pointer controller (PyAutoGUI + Win32 wheel).

    Best-effort: PyAutoGUI's Windows code calls the superseded mouse_event and
    catches PermissionError / OSError itself, so down/up/click return None and
    a refused event cannot be told from an accepted one. The controller treats
    None as success. Use --backend sendinput for input that is acknowledged.
    """

    acknowledges_input = False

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
        """Vertical wheel; positive = up. `units` are raw Windows wheel units
        (WHEEL_DELTA = 120 per notch), exactly as SendInputMouse.scroll sends
        them: pyautogui's Windows _scroll(clicks) passes `clicks` unscaled as
        mouse_event's dwData, so no conversion is needed or applied here."""
        self._pg.scroll(units)

    def hscroll(self, direction: str, ticks: int = 1, notches_per_tick: int = 2,
                units_per_tick: int | None = None) -> None:
        """Horizontal wheel event for "LEFT" / "RIGHT"."""
        delta = _hscroll_delta(direction, ticks, notches_per_tick, units_per_tick)
        if delta is None:
            return

        # mouse_event wants a DWORD: convert the signed delta.
        self._user32.mouse_event(MOUSEEVENTF_HWHEEL, 0, 0, ctypes.c_uint(delta).value, 0)
