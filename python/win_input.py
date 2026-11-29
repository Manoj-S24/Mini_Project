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
