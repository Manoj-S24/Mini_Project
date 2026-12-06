"""Whitelist-only Windows keyboard shortcut sender for the left hand."""

from __future__ import annotations

import ctypes
import os
from ctypes import wintypes

# Windows virtual-key codes.
VK_CONTROL = 0x11
VK_SHIFT = 0x10
VK_ESCAPE = 0x1B
VK_TAB = 0x09
VK_DOWN = 0x28
VK_UP = 0x26
VK_E = 0x45
VK_L = 0x4C
VK_S = 0x53
VK_LWIN = 0x5B

INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002

# Microsoft documents Win+Down as moving the active window down through its
# minimized/windowed/maximized states; Win+Up moves it toward maximized.
# See README for the state-dependent behavior of Win+Down.
SHORTCUT_KEYS = {
    "TASK_VIEW": (VK_LWIN, VK_TAB),
    "MINIMIZE_ACTIVE": (VK_LWIN, VK_DOWN),
    "MAXIMIZE_ACTIVE": (VK_LWIN, VK_UP),
    "FILE_EXPLORER": (VK_LWIN, VK_E),
    "SNIPPING_TOOL": (VK_LWIN, VK_SHIFT, VK_S),
    "LOCK_SCREEN": (VK_LWIN, VK_L),
}


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [
        ("ki", _KEYBDINPUT),
        ("mi", _MOUSEINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


class WindowsShortcutSender:
    """Send a chord with SendInput, attempting key-up even after partial input."""

    def __init__(self, user32=None):
        if user32 is None:
            if os.name != "nt":
                raise RuntimeError("Windows keyboard shortcuts require Windows.")
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.SendInput.argtypes = [
                wintypes.UINT,
                ctypes.POINTER(_INPUT),
                ctypes.c_int,
            ]
            user32.SendInput.restype = wintypes.UINT
        self._user32 = user32

    @staticmethod
    def _events(keys, key_up=False):
        events = (_INPUT * len(keys))()
        flags = KEYEVENTF_KEYUP if key_up else 0
        for index, virtual_key in enumerate(keys):
            events[index].type = INPUT_KEYBOARD
            events[index].ki = _KEYBDINPUT(virtual_key, 0, flags, 0, 0)
        return events

    def send(self, keys) -> None:
        try:
            chord = tuple(int(key) for key in keys)
        except (TypeError, ValueError) as exc:
            raise ValueError("keys must be an iterable of virtual-key codes") from exc
        if not chord or any(key < 1 or key > 0xFE for key in chord):
            raise ValueError("keys must contain valid non-zero virtual-key codes")
        if len(set(chord)) != len(chord):
            raise ValueError("a shortcut chord cannot contain duplicate keys")

        press = self._events(chord, key_up=False)
        release = self._events(tuple(reversed(chord)), key_up=True)
        events = (_INPUT * (len(press) + len(release)))()
        for index, event in enumerate(press):
            events[index] = event
        for offset, event in enumerate(release, start=len(press)):
            events[offset] = event

        inserted = int(self._user32.SendInput(len(events), events, ctypes.sizeof(_INPUT)))
        if inserted != len(events):
            cleanup = self._events(tuple(reversed(chord)), key_up=True)
            try:
                released = int(self._user32.SendInput(len(cleanup), cleanup, ctypes.sizeof(_INPUT)))
            except Exception:
                released = -1
            error = ctypes.get_last_error() if os.name == "nt" else 0
            detail = ""
            if released != len(cleanup):
                detail = (
                    f"; key release also failed ({released}/{len(cleanup)}): "
                    "a modifier may remain down; tap Ctrl, Shift and Win"
                )
            raise OSError(error, f"Windows accepted {inserted}/{len(events)} keyboard events{detail}")


class ShortcutController:
    """Dispatch only the explicitly whitelisted shortcut command identifiers."""

    def __init__(self, sender=None):
        self._sender = sender

    def execute(self, command: str) -> None:
        try:
            keys = SHORTCUT_KEYS[command]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Unsupported shortcut command: {command!r}") from exc

        if self._sender is None:
            self._sender = WindowsShortcutSender()
        self._sender.send(keys)
