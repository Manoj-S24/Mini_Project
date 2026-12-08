"""Whitelist-only Windows keyboard shortcut sender for the left hand."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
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
        # Keep keys whose key-up events Windows has not acknowledged. A
        # partially inserted SendInput batch can otherwise leave a modifier
        # logically held after the command has failed.
        self._pending_keys = []

    @property
    def pending_keys(self):
        """Virtual-key codes that still need a key-up event, in press order."""
        return tuple(self._pending_keys)

    def release_stuck(self) -> bool:
        """Try to release every key still known to be down.

        SendInput reports how many events it inserted. Since release events
        are sent in reverse press order, a partial release removes the tail
        of ``_pending_keys`` and preserves the remaining keys for the next
        frame or shutdown attempt.
        """
        if not self._pending_keys:
            return True

        release_order = tuple(reversed(self._pending_keys))
        events = self._events(release_order, key_up=True)
        try:
            inserted = int(
                self._user32.SendInput(len(events), events, ctypes.sizeof(_INPUT))
            )
        except Exception:
            return False

        # SendInput is documented to return a count from zero through the
        # requested event count. Treat an impossible value as unknown and
        # retain every pending key rather than accidentally declaring the
        # keyboard safe for another chord.
        if inserted < 0 or inserted > len(release_order):
            return False
        if inserted:
            del self._pending_keys[-inserted:]
        return not self._pending_keys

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

        # Never start another chord while a previous modifier/key may still be
        # down. Give the pending key-up events one chance to recover first.
        if self._pending_keys and not self.release_stuck():
            stuck = ", ".join(f"0x{key:02X}" for key in self._pending_keys)
            raise OSError(
                f"Previous shortcut key release is still pending ({stuck}); "
                "no new shortcut was sent"
            )

        press = self._events(chord, key_up=False)
        release = self._events(tuple(reversed(chord)), key_up=True)
        events = (_INPUT * (len(press) + len(release)))()
        for index, event in enumerate(press):
            events[index] = event
        for offset, event in enumerate(release, start=len(press)):
            events[offset] = event

        try:
            inserted = int(
                self._user32.SendInput(len(events), events, ctypes.sizeof(_INPUT))
            )
        except Exception as exc:
            # The call failed before returning a count, so conservatively
            # assume any key in the chord could have been pressed.
            self._pending_keys = list(chord)
            released = self.release_stuck()
            error = ctypes.get_last_error() if os.name == "nt" else 0
            detail = "" if released else "; key release also failed: a modifier may remain down"
            raise OSError(
                error, f"SendInput failed while sending a keyboard chord{detail}"
            ) from exc

        if inserted == len(events):
            return

        if inserted < 0 or inserted > len(events):
            # The API should never return an out-of-range count. Treat the
            # state as unknown rather than risking a stuck modifier.
            self._pending_keys = list(chord)
        else:
            pressed = min(inserted, len(chord))
            released = max(0, inserted - len(chord))
            self._pending_keys = list(chord[:pressed])
            if released:
                del self._pending_keys[-released:]

        cleanup_ok = self.release_stuck()
        error = ctypes.get_last_error() if os.name == "nt" else 0
        detail = ""
        if not cleanup_ok:
            pending = ", ".join(f"0x{key:02X}" for key in self._pending_keys)
            detail = (
                f"; key release also failed: {pending} may remain down; "
                "release will be retried before another shortcut"
            )
        raise OSError(
            error, f"Windows accepted {inserted}/{len(events)} keyboard events{detail}"
        )


@dataclass(frozen=True)
class ShortcutExecutionResult:
    """What the controller can verify about one shortcut request.

    SENT means the keyboard sender accepted the chord; it does not prove that
    the foreground application processed it. APPLIED is reserved for window
    operations whose resulting state was checked by the window cycler.
    NO_TARGET means a window action had no eligible target.
    """

    outcome: str
    message: str
    target: int | None = None


class ShortcutController:
    """Dispatch only the explicitly whitelisted shortcut command identifiers."""

    def __init__(self, sender=None, window_cycler=None):
        self._sender = sender
        self._window_cycler = window_cycler
        # Injected keyboard senders keep the old, host-independent behaviour
        # unless a window cycler is explicitly injected by a test or caller.
        self._window_cycler_disabled = sender is not None and window_cycler is None

    def _get_window_cycler(self):
        if self._window_cycler is None and not self._window_cycler_disabled:
            if os.name != "nt":
                return None
            from window_cycler import WindowsWindowCycler
            self._window_cycler = WindowsWindowCycler()
        return self._window_cycler

    def observe_foreground(self) -> None:
        """Update the minimized-window cycle's MRU order from the active app."""
        cycler = self._get_window_cycler()
        if cycler is not None:
            cycler.observe_foreground()

    @property
    def release_pending(self) -> bool:
        return bool(getattr(self._sender, "pending_keys", ()))

    def release_all(self) -> bool:
        """Release any key left down by an incomplete SendInput batch."""
        if self._sender is None:
            return True
        release = getattr(self._sender, "release_stuck", None)
        return True if release is None else bool(release())

    def execute(self, command: str) -> ShortcutExecutionResult:
        if command == "MINIMIZE_ACTIVE":
            cycler = self._get_window_cycler()
            if cycler is not None:
                # Use SW_MINIMIZE, not Win+Down: Win+Down first restores a
                # maximized window and requires a second gesture to minimize it.
                if not cycler.minimize_foreground():
                    return ShortcutExecutionResult(
                        "NO_TARGET", "No eligible foreground window to minimize"
                    )
                return ShortcutExecutionResult(
                    "APPLIED", "Active window minimized"
                )

        if command == "MAXIMIZE_ACTIVE":
            cycler = self._get_window_cycler()
            if cycler is not None:
                # Do not fall back to Win+Up: with no minimized window that
                # would act on an unrelated already-active application.
                target = cycler.maximize_next_minimized()
                if target is None:
                    return ShortcutExecutionResult(
                        "NO_TARGET", "No minimized application window available"
                    )
                return ShortcutExecutionResult(
                    "APPLIED", "Minimized application window restored and maximized",
                    int(target),
                )

        try:
            keys = SHORTCUT_KEYS[command]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Unsupported shortcut command: {command!r}") from exc

        if self._sender is None:
            self._sender = WindowsShortcutSender()
        self._sender.send(keys)
        return ShortcutExecutionResult(
            "SENT", "Keyboard shortcut input was accepted by the sender; "
            "target application handling is not verified",
        )
