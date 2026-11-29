"""Tests for the cursor engine, including a cross-check against the real C code."""

import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

PYTHON_DIR = Path(__file__).resolve().parents[1] / "python"
sys.path.insert(0, str(PYTHON_DIR))

from cursor_filter import (  # noqa: E402
    DllCursorEngine,
    PythonCursorEngine,
    load_engine,
)

HAS_GCC = shutil.which("gcc") is not None
IS_WINDOWS = sys.platform == "win32"
LIB_SUFFIX = ".dll" if IS_WINDOWS else ".so"
SHARED = ["-shared"] if IS_WINDOWS else ["-shared", "-fPIC"]
MATH_LIB = [] if IS_WINDOWS else ["-lm"]


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def tick(self, dt):
        self.t += dt


def test_map_to_screen_region_and_clamping():
    e = PythonCursorEngine()
    assert e.map_to_screen(0.2, 0.2, 1920, 1080) == (0, 0)
    assert e.map_to_screen(0.8, 0.8, 1920, 1080) == (1919, 1079)
    assert e.map_to_screen(0.5, 0.5, 1920, 1080) == (960, 540)
    assert e.map_to_screen(-3.0, 9.0, 1920, 1080) == (0, 1079)
    assert e.map_to_screen(float("nan"), float("inf"), 1920, 1080) == (960, 540)
    assert e.map_to_screen(0.5, 0.5, 0, 0) == (0, 0)


def test_first_sample_passes_through_and_reset_restarts():
    clock = FakeClock()
    e = PythonCursorEngine(clock=clock)
    assert e.smooth(0.3, 0.7, 0.8) == (0.3, 0.7)
    clock.tick(1 / 30)
    sx, _ = e.smooth(0.31, 0.7, 0.8)
    assert 0.3 < sx < 0.31                       # smoothed, not instant
    e.reset()
    assert e.smooth(0.9, 0.1, 0.8) == (0.9, 0.1)


def test_steady_input_converges_and_bad_input_keeps_last_output():
    clock = FakeClock()
    e = PythonCursorEngine(clock=clock)
    e.smooth(0.2, 0.2, 0.8)
    for _ in range(120):
        clock.tick(1 / 30)
        sx, sy = e.smooth(0.6, 0.4, 0.8)
    assert sx == pytest.approx(0.6, abs=1e-3) and sy == pytest.approx(0.4, abs=1e-3)
    assert e.smooth(float("nan"), 0.0, 0.8) == (sx, sy)


def test_faster_hand_gets_less_smoothing():
    def lag_after_one_step(step):
        clock = FakeClock()
        e = PythonCursorEngine(clock=clock)
        e.smooth(0.5, 0.5, 1.0)
        clock.tick(1 / 30)
        sx, _ = e.smooth(0.5 + step, 0.5, 1.0)
        return (0.5 + step - sx) / step

    assert lag_after_one_step(0.2) < lag_after_one_step(0.005)


def test_configure_changes_lag_and_ignores_invalid_values():
    def sx_after_ramp(beta):
        clock = FakeClock()
        e = PythonCursorEngine(clock=clock)
        e.configure(beta=beta)
        e.smooth(0.2, 0.5, 1.0)
        for i in range(1, 40):
            clock.tick(1 / 30)
            sx, _ = e.smooth(0.2 + 0.01 * i, 0.5, 1.0)
        return sx

    assert sx_after_ramp(30.0) > sx_after_ramp(4.0)       # higher beta follows closer

    e = PythonCursorEngine()
    e.configure(min_cutoff=-1, beta=float("nan"), d_cutoff=0)
    assert (e.min_cutoff, e.beta, e.d_cutoff) == (1.2, 8.0, 1.0)


def test_load_engine_falls_back_when_library_is_missing_or_unloadable(tmp_path):
    messages = []
    assert load_engine(tmp_path / "nope.dll", log=messages.append).name == "python"

    broken = tmp_path / "broken.dll"
    broken.write_bytes(b"not a library")
    assert load_engine(broken, log=messages.append).name == "python"
    assert len(messages) == 2 and all("Python engine" in m for m in messages)


@pytest.mark.skipif(not HAS_GCC, reason="needs gcc to build cursor_engine.c")
def test_outdated_library_is_rejected_not_silently_used(tmp_path):
    """The DLL committed on the test branch predates the One Euro filter and
    lacks set_smoothing_params; using it would make tuning a silent no-op."""
    src = tmp_path / "old.c"
    src.write_text(
        "void map_to_screen(float x,float y,int w,int h,int*sx,int*sy){*sx=0;*sy=0;}\n"
        "void smooth_coordinates(float x,float y,float a,float*ox,float*oy){*ox=x;*oy=y;}\n"
        "void reset_smoothing(void){}\n"
    )
    lib = tmp_path / f"old{LIB_SUFFIX}"
    subprocess.run(["gcc", *SHARED, "-o", str(lib), str(src)], check=True)

    messages = []
    engine = load_engine(lib, log=messages.append)
    assert engine.name == "python"
    assert "Rebuild" in messages[0] and "set_smoothing_params" in messages[0]


@pytest.mark.skipif(not HAS_GCC, reason="needs gcc to build cursor_engine.c")
def test_python_port_matches_the_real_c_engine(tmp_path):
    lib = tmp_path / f"cursor_engine{LIB_SUFFIX}"
    subprocess.run(
        ["gcc", "-O2", *SHARED, "-o", str(lib),
         str(PYTHON_DIR / "cursor_engine.c"), *MATH_LIB],
        check=True,
    )
    c_engine = DllCursorEngine(lib)
    assert load_engine(lib, log=lambda m: None).name == "dll"

    # Both read CLOCK_MONOTONIC; call them back to back so dt is identical.
    py_engine = PythonCursorEngine(clock=time.monotonic)

    for beta in (8.0, 15.0):
        c_engine.configure(1.2, beta, 1.0)
        py_engine.configure(1.2, beta, 1.0)
        c_engine.reset()
        py_engine.reset()

        xs = [0.30, 0.31, 0.30, 0.42, 0.55, 0.70, 0.70, 0.69, 0.30, 0.30, 0.30, 0.31]
        for i, x in enumerate(xs):
            y = 0.5 + 0.01 * (i % 3)
            c = c_engine.smooth(x, y, 0.8)
            p = py_engine.smooth(x, y, 0.8)
            assert c[0] == pytest.approx(p[0], abs=2e-3)
            assert c[1] == pytest.approx(p[1], abs=2e-3)
            time.sleep(0.012)

    # Mapping must agree to the exact pixel.
    for x in (0.0, 0.19, 0.2, 0.333, 0.5, 0.777, 0.8, 1.0):
        for y in (0.0, 0.25, 0.5, 0.75, 1.0):
            cx, cy = c_engine.map_to_screen(x, y, 1920, 1080)
            px, py = py_engine.map_to_screen(x, y, 1920, 1080)
            assert (cx, cy) == (px, py)
