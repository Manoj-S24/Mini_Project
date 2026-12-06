"""Regression tests for the follow-up fixes after the read-only audit of 5e885a7.

Each test names the finding it pins (A-01 ... A-09) and fails on the code
before the fix.
"""

import io
import contextlib
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import trace_log  # noqa: E402
import watchdog as watchdog_module  # noqa: E402
import win_input  # noqa: E402
from pointer_controller import PointerConfig, PointerController  # noqa: E402
from test_hardening_5e885a7 import Clock, RefusingMouse, frame, make_ctl, start_drag_on  # noqa: E402
from test_pointer_controller import SCREEN, FakeEngine, FakeMouse  # noqa: E402
from test_sendinput import FakeUser32  # noqa: E402
from trace_log import FrameTrace, TracingMouse  # noqa: E402


class StuckRightUser32(FakeUser32):
    """A click batch inserts only the press; lone releases are refused until healed."""

    def __init__(self):
        super().__init__()
        self.heal = False
        self.lone_releases = 0

    def SendInput(self, count, events, size):
        flags = [events[i].mi.dwFlags for i in range(count)]
        if count == 2:
            self.sent.append(events[0].mi)
            return 1
        if flags[0] in (win_input.MOUSEEVENTF_RIGHTUP, win_input.MOUSEEVENTF_LEFTUP):
            self.lone_releases += 1
            if not self.heal:
                return 0
        self.sent.append(events[0].mi)
        return 1


def stuck_controller():
    api = StuckRightUser32()
    mouse = win_input.SendInputMouse(user32=api)
    ctl = PointerController(mouse, FakeEngine(), SCREEN, PointerConfig(), clock=Clock())
    return ctl, mouse, api


def test_a01_release_all_releases_a_button_the_adapter_still_holds():
    ctl, mouse, api = stuck_controller()
    assert mouse.right_click() is False
    assert mouse.buttons_held() == {"right"} and not ctl.release_pending
    api.heal = True                              # Windows would accept it now
    ctl.release_all()                            # what main.py's finally block calls
    assert mouse.buttons_held() == set()


def test_a01_release_all_leaves_a_healthy_adapter_alone():
    ctl, mouse, api = stuck_controller()
    before = len(api.sent)
    ctl.release_all()
    assert len(api.sent) == before and api.lone_releases == 0


def test_a01_release_all_survives_an_adapter_that_raises():
    class Raising(FakeMouse):
        def buttons_held(self):
            return {"right"}

        def release_buttons(self):
            raise OSError("boom")

    ctl, _, _ = make_ctl(mouse=Raising())
    ctl.release_all()                            # must not raise (called from finally)


@pytest.mark.parametrize("kw", [
    {"release_threshold": float("inf")},
    {"pinch_threshold": float("inf"), "release_threshold": float("inf")},
    {"pinch_threshold": float("nan")},
    {"release_threshold": float("nan")},
])
def test_a05_non_finite_pinch_thresholds_are_rejected(kw):
    with pytest.raises(ValueError):
        PointerConfig(**kw)


def test_a05_default_thresholds_still_accepted():
    cfg = PointerConfig()
    assert (cfg.pinch_threshold, cfg.release_threshold) == (0.33, 0.47)


class WheelRefusedUser32(FakeUser32):
    def SendInput(self, count, events, size):
        if events[0].mi.dwFlags in (win_input.MOUSEEVENTF_WHEEL, win_input.MOUSEEVENTF_HWHEEL):
            return 0
        return super().SendInput(count, events, size)


def test_a06_wheel_methods_report_whether_windows_inserted_the_event():
    ok = win_input.SendInputMouse(user32=FakeUser32())
    assert ok.scroll(120) is True
    assert ok.hscroll("LEFT", 1, units_per_tick=240) is True
    assert ok.hscroll("NONE") is None                    # nothing was sent

    refused = win_input.SendInputMouse(user32=WheelRefusedUser32())
    assert refused.scroll(120) is False
    assert refused.hscroll("RIGHT", 1) is False
    assert refused.failures == 2


def test_a06_the_trace_shows_a_refused_wheel_event():
    traced = TracingMouse(win_input.SendInputMouse(user32=WheelRefusedUser32()))
    traced.scroll(120)
    traced.take()
    assert traced.last_results == ["REFUSED"]
    good = TracingMouse(win_input.SendInputMouse(user32=FakeUser32()))
    good.scroll(120)
    good.take()
    assert good.last_results == ["ok"]


def test_a07_watchdog_help_names_the_real_range():
    import main
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        with pytest.raises(SystemExit):
            main.build_parser().parse_args(["--help"])
    text = " ".join(buf.getvalue().split())
    assert "(default: 1.0; allowed 0.2 s to 60 s)" in text


def test_a08_the_csv_is_closed_when_the_meta_file_cannot_be_written(tmp_path, monkeypatch):
    opened = []
    real_open = open

    def fake_open(path, *a, **k):
        if str(path).endswith(".meta.json"):
            raise OSError("disk full")
        handle = real_open(path, *a, **k)
        opened.append(handle)
        return handle

    monkeypatch.setattr(trace_log, "open", fake_open, raising=False)
    with pytest.raises(OSError):
        FrameTrace(tmp_path / "t.csv", TracingMouse(FakeMouse()), meta={"backend": "x"})
    assert opened and opened[0].closed


def test_a02_the_watchdog_log_does_not_claim_a_release_that_was_refused():
    messages = []
    ctl, mouse, clock = make_ctl(mouse=RefusingMouse(99))
    start_drag_on(ctl, clock)
    clock.t += 1.5
    dog = watchdog_module.Watchdog(ctl, stale_after=1.0, interval=0.01, log=messages.append)
    dog.start()
    deadline = time.time() + 2
    while not messages and time.time() < deadline:
        time.sleep(0.01)
    dog.stop()
    assert messages and "refused" in messages[0] and "retried" in messages[0]
    assert "input released." not in messages[0]


def test_a02_the_watchdog_log_still_says_released_when_it_was():
    messages = []
    ctl, mouse, clock = make_ctl()
    start_drag_on(ctl, clock)
    clock.t += 1.5
    dog = watchdog_module.Watchdog(ctl, stale_after=1.0, interval=0.01, log=messages.append)
    dog.start()
    deadline = time.time() + 2
    while not messages and time.time() < deadline:
        time.sleep(0.01)
    dog.stop()
    assert messages and "input released." in messages[0]


def test_a09_stop_does_not_hide_a_thread_that_is_still_alive():
    gate = threading.Event()

    class Hang:
        def watchdog_check(self, now=None, stale_after=1.0):
            gate.wait(5)
            return False

    dog = watchdog_module.Watchdog(Hang(), interval=0.01)
    dog.start()
    time.sleep(0.1)
    try:
        dog.stop()
        assert dog.running is True               # honest: it has not ended
    finally:
        gate.set()
        time.sleep(0.2)
    dog.stop()
    assert dog.running is False
