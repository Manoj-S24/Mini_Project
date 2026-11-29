"""Cursor smoothing + screen mapping engine.

Two interchangeable implementations with the same interface:

    DllCursorEngine     wraps the C library (cursor_engine.dll) - the primary,
                        fastest path and the project's Python-C integration.
    PythonCursorEngine  a line-for-line port of cursor_engine.c, used
                        automatically when the DLL cannot be loaded (missing
                        file, 32-bit/64-bit mismatch, non-Windows machine).

    engine = load_engine()
    x, y = engine.smooth_map(tip_x, tip_y, alpha, screen_w, screen_h)
    engine.reset()                      # call when tracking is lost

Algorithm (both implementations): One Euro filter (Casiez et al., CHI 2012).
Slow hand -> strong smoothing (no jitter). Fast hand -> light smoothing (no lag).
Tune with configure(min_cutoff, beta, d_cutoff):
    lower min_cutoff -> less jitter when the finger is still, more lag
    higher beta      -> less lag while moving, a little more jitter
"""

from __future__ import annotations

import ctypes
import math
import struct
import time
from pathlib import Path

PI = 3.14159265358979

# Central part of the camera frame that maps to the whole screen. Must match
# the constants in cursor_engine.c (region_min_* / region_max_*).
DEFAULT_REGION = (0.20, 0.80, 0.20, 0.80)  # min_x, max_x, min_y, max_y

# Defaults of cursor_engine.c.
C_MIN_CUTOFF = 1.2
C_BETA = 8.0
C_D_CUTOFF = 1.0


def _f32(value: float) -> float:
    """Round a Python float to the nearest float32 (what the C engine uses)."""
    return struct.unpack("f", struct.pack("f", value))[0]


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else high if value > high else value


def _alpha_from_cutoff(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * PI * cutoff)
    return 1.0 / (1.0 + tau / dt)


class PythonCursorEngine:
    """Pure-Python port of cursor_engine.c (same maths, same edge cases)."""

    name = "python"

    def __init__(self, clock=time.monotonic, region=DEFAULT_REGION):
        self._clock = clock
        self._region = tuple(region)
        self.min_cutoff = C_MIN_CUTOFF
        self.beta = C_BETA
        self.d_cutoff = C_D_CUTOFF
        self.reset()

    def configure(self, min_cutoff=None, beta=None, d_cutoff=None) -> None:
        if min_cutoff is not None and math.isfinite(min_cutoff) and min_cutoff > 0.0:
            self.min_cutoff = float(min_cutoff)
        if beta is not None and math.isfinite(beta) and beta >= 0.0:
            self.beta = float(beta)
        if d_cutoff is not None and math.isfinite(d_cutoff) and d_cutoff > 0.0:
            self.d_cutoff = float(d_cutoff)

    def reset(self) -> None:
        self._initialized = False
        self._sx = self._sy = 0.0
        self._px = self._py = 0.0
        self._speed = 0.0
        self._last_time = 0.0

    def smooth(self, x: float, y: float, alpha: float = 0.8):
        # Bad input: keep the last good output.
        if not (math.isfinite(x) and math.isfinite(y)):
            return (self._sx, self._sy) if self._initialized else (0.5, 0.5)

        if not math.isfinite(alpha):
            alpha = 0.8
        alpha = _clamp(alpha, 0.01, 1.0)

        t = self._clock()

        if not self._initialized:
            self._sx, self._sy = x, y
            self._px, self._py = x, y
            self._speed = 0.0
            self._last_time = t
            self._initialized = True
            return (x, y)

        dt = _clamp(t - self._last_time, 1.0 / 240.0, 0.2)
        self._last_time = t

        raw_speed = math.hypot(x - self._px, y - self._py) / dt
        a_speed = _alpha_from_cutoff(self.d_cutoff, dt)
        self._speed = a_speed * raw_speed + (1.0 - a_speed) * self._speed

        cutoff = self.min_cutoff + self.beta * self._speed
        a = min(_alpha_from_cutoff(cutoff, dt), alpha)

        self._sx = a * x + (1.0 - a) * self._sx
        self._sy = a * y + (1.0 - a) * self._sy
        self._px, self._py = x, y
        return (self._sx, self._sy)

    def map_to_screen(self, x: float, y: float, screen_width: int, screen_height: int):
        min_x, max_x, min_y, max_y = self._region
        screen_width = max(int(screen_width), 1)
        screen_height = max(int(screen_height), 1)

        if not math.isfinite(x):
            x = 0.5
        if not math.isfinite(y):
            y = 0.5

        # The C engine works in float32. Rounding the same way here makes the
        # fallback land on the identical pixel (0.5 -> 960, not 959).
        min_x, max_x, min_y, max_y = (_f32(v) for v in (min_x, max_x, min_y, max_y))
        x = _clamp(_f32(x), min_x, max_x)
        y = _clamp(_f32(y), min_y, max_y)

        nx = _f32(_f32(x - min_x) / _f32(max_x - min_x))
        ny = _f32(_f32(y - min_y) / _f32(max_y - min_y))
        return (
            int(_f32(_f32(nx * _f32(screen_width - 1)) + 0.5)),
            int(_f32(_f32(ny * _f32(screen_height - 1)) + 0.5)),
        )

    def smooth_map(self, x, y, alpha, screen_width, screen_height):
        sx, sy = self.smooth(x, y, alpha)
        return self.map_to_screen(sx, sy, screen_width, screen_height)


class OutdatedLibraryError(OSError):
    """The compiled library does not match the current cursor_engine.c."""


class DllCursorEngine:
    """ctypes wrapper around cursor_engine.dll / .so (see cursor_engine.c)."""

    name = "dll"

    def __init__(self, dll_path: str | Path):
        self._lib = ctypes.CDLL(str(dll_path))
        f, pf = ctypes.c_float, ctypes.POINTER(ctypes.c_float)
        i, pi = ctypes.c_int, ctypes.POINTER(ctypes.c_int)

        lib = self._lib
        lib.map_to_screen.argtypes = [f, f, i, i, pi, pi]
        lib.map_to_screen.restype = None
        lib.smooth_coordinates.argtypes = [f, f, f, pf, pf]
        lib.smooth_coordinates.restype = None
        lib.reset_smoothing.argtypes = []
        lib.reset_smoothing.restype = None

        # set_smoothing_params exists only in the One Euro build of
        # cursor_engine.c. An older DLL (dead zone + fixed EMA) lacks it, so
        # tuning would silently do nothing: treat that DLL as out of date.
        if not hasattr(lib, "set_smoothing_params"):
            raise OutdatedLibraryError(
                f"{Path(dll_path).name} is older than cursor_engine.c "
                "(no set_smoothing_params). Rebuild it with: "
                "gcc -O2 -shared -o python/cursor_engine.dll python/cursor_engine.c"
            )
        self._has_params = True
        lib.set_smoothing_params.argtypes = [f, f, f]
        lib.set_smoothing_params.restype = None

    def configure(self, min_cutoff=None, beta=None, d_cutoff=None) -> None:
        if not self._has_params:
            return
        # The C function ignores invalid values, so pass the defaults for
        # anything the caller did not set.
        self._lib.set_smoothing_params(
            C_MIN_CUTOFF if min_cutoff is None else min_cutoff,
            C_BETA if beta is None else beta,
            C_D_CUTOFF if d_cutoff is None else d_cutoff,
        )

    def reset(self) -> None:
        self._lib.reset_smoothing()

    def smooth(self, x: float, y: float, alpha: float = 0.8):
        out_x, out_y = ctypes.c_float(), ctypes.c_float()
        self._lib.smooth_coordinates(
            ctypes.c_float(x), ctypes.c_float(y), ctypes.c_float(alpha),
            ctypes.byref(out_x), ctypes.byref(out_y),
        )
        return (out_x.value, out_y.value)

    def map_to_screen(self, x: float, y: float, screen_width: int, screen_height: int):
        out_x, out_y = ctypes.c_int(), ctypes.c_int()
        self._lib.map_to_screen(
            ctypes.c_float(x), ctypes.c_float(y),
            int(screen_width), int(screen_height),
            ctypes.byref(out_x), ctypes.byref(out_y),
        )
        return (out_x.value, out_y.value)

    def smooth_map(self, x, y, alpha, screen_width, screen_height):
        sx, sy = self.smooth(x, y, alpha)
        return self.map_to_screen(sx, sy, screen_width, screen_height)


DEFAULT_DLL_PATH = Path(__file__).resolve().parent / "cursor_engine.dll"


def load_engine(dll_path: str | Path | None = None, log=print):
    """Return the C engine if it loads, otherwise the Python port.

    Never raises for a missing or incompatible library: the pointer must keep
    working on a machine that has no compiler and a different Python bitness.
    """
    dll_path = Path(dll_path) if dll_path is not None else DEFAULT_DLL_PATH

    try:
        if not dll_path.is_file():
            raise FileNotFoundError(f"{dll_path} not found")
        engine = DllCursorEngine(dll_path)
        log(f"Cursor engine: C library ({dll_path.name})")
        return engine
    except (OSError, AttributeError) as error:
        log(f"Cursor engine: C library not used ({error}); using the Python engine.")
        return PythonCursorEngine()
