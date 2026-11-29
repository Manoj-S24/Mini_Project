"""Diagnostics overlay: pure drawing plus latency percentiles (2d)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

import diagnostics  # noqa: E402
from diagnostics import DiagnosticsState, LatencyWindow, percentile  # noqa: E402


def blank_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


def test_percentile_uses_nearest_rank():
    values = list(range(1, 101))
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 95
    assert percentile(values, 0) == 1
    assert percentile(values, 100) == 100
    assert percentile([], 50) == 0.0
    assert percentile([7.0], 95) == 7.0


def test_latency_window_keeps_only_the_last_120_frames():
    window = LatencyWindow()
    for i in range(300):
        window.add(float(i))
    assert len(window) == 120
    assert window.values() == [float(i) for i in range(180, 300)]
    assert window.p50() == pytest.approx(239.5, abs=1)   # 0-based ranks 59/60
    assert window.p95() == pytest.approx(294, abs=1)


def test_latency_window_ignores_bad_values():
    window = LatencyWindow()
    window.add(float("nan"))
    window.add(float("inf"))
    window.add(-1.0)
    window.add(3.5)
    assert window.values() == [3.5]


def test_overlay_toggle_draws_nothing_when_hidden_and_returns_the_same_frame():
    frame = blank_frame()
    before = frame.copy()
    state = DiagnosticsState(visible=False)
    assert diagnostics.draw_overlay(frame, state) is frame
    assert np.array_equal(frame, before)

    state.visible = True
    assert diagnostics.draw_overlay(frame, state) is frame
    assert not np.array_equal(frame, before)


def test_overlay_reports_every_diagnostic(monkeypatch):
    texts = []
    monkeypatch.setattr(diagnostics.cv2, "putText", lambda *args: texts.append(args[1]))

    state = DiagnosticsState(
        visible=True,
        raw_gesture="MOVE",
        stable_gesture="SCROLL_MODE",
        pinch_ratio=0.412,
        min_ratio=0.286,
        pinch_state="pinching",
        fist=True,
        fps=58.4,
        engine="dll",
        paused=True,
        warning="Target window is elevated: run as Administrator",
    )
    for ms in range(1, 121):
        state.latency.add(float(ms))

    diagnostics.draw_overlay(blank_frame(), state)
    joined = "\n".join(texts)
    assert "raw=MOVE" in joined and "stable=SCROLL_MODE" in joined
    assert "0.41" in joined
    assert "min=0.29" in joined and "state=pinching" in joined and "fist=yes" in joined
    assert "58.4" in joined
    assert "p50=" in joined and "p95=" in joined and "120" in joined
    assert "dll" in joined
    assert "paused" in joined.lower()
    assert "run as Administrator" in joined


def test_overlay_survives_missing_optional_values(monkeypatch):
    monkeypatch.setattr(diagnostics.cv2, "putText", lambda *args: None)
    state = DiagnosticsState(visible=True, pinch_ratio=None, engine="python")
    assert diagnostics.draw_overlay(blank_frame(), state) is not None
