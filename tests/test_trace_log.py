"""The --trace recorder: it must record faithfully and change nothing."""

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

import main  # noqa: E402
from cursor_filter import PythonCursorEngine  # noqa: E402
from gesture_recognizer import GestureResult  # noqa: E402
from pointer_controller import PointerConfig, PointerController  # noqa: E402
from test_main_loop import (  # noqa: E402
    Clock,
    FakeCamera,
    ScriptedRecognizer,
    ScriptedTracker,
)
from test_pointer_controller import FakeMouse, make_hand  # noqa: E402
from trace_log import COLUMNS, FrameTrace, TracingMouse  # noqa: E402


class StopAfter:
    def __init__(self, frames):
        self.n, self.frames = 0, frames

    def poll(self):
        self.n += 1
        return ["stop"] if self.n > self.frames else []


def test_tracing_mouse_forwards_everything_and_notes_button_events_with_position():
    fake = FakeMouse()
    traced = TracingMouse(fake)

    traced.move(5, 6)
    traced.right_click()
    traced.click()
    traced.scroll(120)

    assert [e[0] for e in fake.events] == ["move", "right_click", "click", "scroll"]
    assert traced.size is not None and traced.position() == (5, 6)

    moves, events = traced.take()
    assert moves == 1
    assert events == ["right_click@5,6", "click@5,6", "scroll@5,6"]
    assert traced.take() == (0, [])                       # cleared


def test_trace_file_has_a_header_and_is_flushed_row_by_row(tmp_path):
    path = tmp_path / "t.csv"
    trace = FrameTrace(path, TracingMouse(FakeMouse()))
    try:
        header = path.read_text(encoding="utf-8").splitlines()[0]
        assert header.split(",") == list(COLUMNS)         # readable before close
    finally:
        trace.close()
        trace.close()                                      # closing twice is fine


def test_a_right_click_session_is_fully_visible_in_the_trace(tmp_path):
    move = GestureResult("MOVE")
    fake = FakeMouse()
    traced = TracingMouse(fake)
    ctl = PointerController(
        traced, PythonCursorEngine(clock=lambda: 0.0), (1920, 1080), PointerConfig()
    )

    open_hand = [make_hand((0.5, 0.5))]
    pinched = [make_hand((0.5, 0.5), middle_pinch=0.10)]
    opened = [make_hand((0.5, 0.5), middle_pinch=0.60)]
    frames = [open_hand] * 5 + [pinched] * 4 + [opened] + [[]] * 3
    results = [move] * 10
    path = tmp_path / "trace.csv"

    trace = FrameTrace(path, traced)
    try:
        main.run_loop(
            FakeCamera([True] * len(frames)), ScriptedTracker(frames),
            ScriptedRecognizer(results), ctl, StopAfter(len(frames)),
            show=lambda f: False, clock=Clock(), sleep=lambda s: None, trace=trace,
        )
    finally:
        trace.close()

    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    assert list(rows[0].keys()) == list(COLUMNS)
    assert len(rows) == len(frames)                       # one row per frame

    pinched_rows = rows[5:9]
    assert all(r["hand"] == "1" for r in pinched_rows)
    assert all(float(r["right_ratio"]) < 0.28 for r in pinched_rows)
    assert pinched_rows[-1]["right_pinching"] == "1"

    click_rows = [r for r in rows if "right_click@" in r["events"]]
    assert len(click_rows) == 1
    assert click_rows[0]["right_pinching"] == "0"         # the pinch had just opened
    assert float(click_rows[0]["right_ratio"]) > 0.40

    lost = rows[-1]
    assert lost["hand"] == "0" and lost["right_ratio"] == "" and lost["handedness_score"] == ""


def test_tracing_does_not_change_what_the_controller_does(tmp_path):
    move = GestureResult("MOVE")
    frames = [[make_hand((0.5, 0.5))]] * 5 + [[make_hand((0.5, 0.5), middle_pinch=0.1)]] * 4
    frames += [[make_hand((0.5, 0.5), middle_pinch=0.6)]]

    def run(wrap):
        fake = FakeMouse()
        mouse = TracingMouse(fake) if wrap else fake
        ctl = PointerController(
            mouse, PythonCursorEngine(clock=lambda: 0.0), (1920, 1080), PointerConfig()
        )
        trace = FrameTrace(tmp_path / f"{wrap}.csv", mouse) if wrap else None
        main.run_loop(
            FakeCamera([True] * len(frames)), ScriptedTracker(frames),
            ScriptedRecognizer([move] * len(frames)), ctl, StopAfter(len(frames)),
            show=lambda f: False, clock=Clock(), sleep=lambda s: None, trace=trace,
        )
        if trace:
            trace.close()
        return fake.events

    assert run(wrap=True) == run(wrap=False)


def test_trace_option_is_off_by_default_and_takes_a_path():
    parser = main.build_parser()
    assert parser.parse_args([]).trace is None
    assert parser.parse_args(["--trace", "x.csv"]).trace == "x.csv"


def test_main_reports_an_unwritable_trace_path_instead_of_crashing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(main, "create_mouse", lambda backend: FakeMouse_with_size())
    monkeypatch.setattr(main, "load_engine", lambda: PythonCursorEngine())
    bad = tmp_path / "no_such_folder" / "t.csv"
    assert main.main(["--trace", str(bad)]) == 2
    assert "Cannot write the trace file" in capsys.readouterr().out


class FakeMouse_with_size(FakeMouse):
    def size(self):
        return (1920, 1080)
