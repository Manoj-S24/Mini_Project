"""Regression tests for the findings of the fresh verification of commit 5e885a7.

Each section names the report item it covers:
  3.2  left-to-right ownership handoff on the release frame (seen 3 times in trace.csv)
  3.3  a stalled loop with a drag held (8.476 s gap in trace.csv): the watchdog
  4.1  scroll entry bypassed the release retry (_leave_pointing)
  4.2  the right pinch ignored release_pending
  4.3  SendInput moved and pressed while a release was unresolved
  4.5  the trace logged attempts only and no no-frame iterations
  4.6  NaN / inf configuration values were accepted
  4.4  the default PyAutoGUI backend gives no acknowledgement (labelled)
plus the right-click gate the trace itself exposed: a clean right pinch that
opened while the hand was classified as a fist was thrown away (5 of 50
attempts in trace.csv).
"""

import csv
import json
import math
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import win_input  # noqa: E402
from gesture_recognizer import GestureResult  # noqa: E402
from pointer_controller import PointerConfig, PointerController  # noqa: E402
from test_pointer_controller import (  # noqa: E402
    H, MOVE, NONE, SCREEN, W, FakeEngine, FakeMouse, Rig, make_hand, scroll,
)
from test_sendinput import FakeUser32  # noqa: E402


def non_move(rig):
    return [e[0] for e in rig.mouse.events if e[0] != "move"]


def open_hand():
    return make_hand()


# ============================================================ 3.2 ownership

def test_the_right_pinch_cannot_take_over_on_the_frame_the_left_pinch_releases():
    rig = Rig()
    rig.aim()
    for _ in range(3):                                   # a short left pinch
        rig.step(make_hand(pinch=0.20), MOVE)
    assert rig.ctl.pinching

    # trace.csv rows 22086-22087: left 0.272 -> 0.846 while right is already 0.182
    rig.step(make_hand(pinch=0.85, middle_pinch=0.18), MOVE)
    assert non_move(rig) == ["click"]
    assert not rig.ctl.right_pinching, "the right pinch must not acquire on the release frame"

    for _ in range(6):                                   # right stays closed
        rig.step(make_hand(pinch=0.85, middle_pinch=0.18), MOVE)
    assert not rig.ctl.right_pinching
    rig.step(make_hand(pinch=0.85, middle_pinch=0.60), MOVE)   # and opens
    assert non_move(rig) == ["click"], "no right click may follow the left click"

    for _ in range(8):                                   # a fresh close still works
        rig.step(open_hand(), MOVE)
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), MOVE)
    assert rig.ctl.right_pinching
    rig.step(make_hand(middle_pinch=0.60), MOVE)
    assert non_move(rig) == ["click", "right_click"]


def test_the_exact_ratios_of_the_two_trace_sequences_give_one_click_and_no_right_click():
    # (left_ratio, right_ratio) from trace.csv, preceded by an open hand
    sequences = {
        "rows 22086-22091": [
            (0.272, 0.773), (0.846, 0.182), (0.801, 0.371),
            (0.744, 0.373), (0.659, 0.390), (0.514, 0.411),
        ],
        "rows 23537-23541": [
            (0.195, 0.698), (0.229, 0.569), (0.194, 0.813),
            (0.511, 0.264), (1.046, 0.796),
        ],
        "rows 24972-24979 (a third one the report missed)": [
            (0.366, 0.429), (0.468, 0.329), (0.456, 0.291),
            (0.475, 0.275), (0.630, 0.224), (0.854, 0.247), (0.955, 0.308),
        ],
    }
    for name, ratios in sequences.items():
        rig = Rig()
        rig.aim()
        for _ in range(2):
            rig.step(make_hand(pinch=0.20), MOVE)       # the left pinch that is active first
        for left, right in ratios:
            rig.step(make_hand(pinch=left, middle_pinch=right), MOVE)
        assert "right_click" not in non_move(rig), name
        assert non_move(rig).count("click") <= 1, name


def test_the_left_pinch_cannot_take_over_on_the_frame_the_right_pinch_releases():
    rig = Rig()
    rig.aim()
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), MOVE)
    assert rig.ctl.right_pinching

    rig.step(make_hand(pinch=0.18, middle_pinch=0.60), MOVE)
    assert non_move(rig) == ["right_click"]
    assert not rig.ctl.pinching

    for _ in range(6):
        rig.step(make_hand(pinch=0.18, middle_pinch=0.60), MOVE)
    assert not rig.ctl.pinching
    rig.step(make_hand(pinch=0.85), MOVE)
    assert non_move(rig) == ["right_click"]

    for _ in range(8):
        rig.step(open_hand(), MOVE)
    for _ in range(2):
        rig.step(make_hand(pinch=0.10), MOVE)
    rig.step(make_hand(pinch=0.85), MOVE)
    assert non_move(rig) == ["right_click", "click"]


def test_a_drag_drop_frame_does_not_hand_the_hand_to_the_right_pinch():
    rig = Rig()
    rig.aim()
    for _ in range(10):
        rig.step(make_hand(pinch=0.10), MOVE)
    assert rig.ctl.dragging

    rig.step(make_hand(pinch=0.90, middle_pinch=0.10), MOVE)       # drop + right closes
    assert len(rig.mouse.kinds("up")) == 1
    assert not rig.ctl.right_pinching
    for _ in range(4):
        rig.step(make_hand(pinch=0.90, middle_pinch=0.10), MOVE)
    rig.step(make_hand(pinch=0.90, middle_pinch=0.60), MOVE)
    assert not rig.mouse.kinds("right_click")


# ====================================================== 4.1 scroll-entry release

class RefusingMouse(FakeMouse):
    """FakeMouse whose release is refused `refusals` times, then accepted."""

    def __init__(self, refusals):
        super().__init__()
        self.refusals = refusals

    def up(self):
        self.events.append(("up",))
        if self.refusals > 0:
            self.refusals -= 1
            return False
        return True


def rig_with(mouse, **cfg):
    rig = Rig(**cfg)
    rig.mouse = mouse
    rig.ctl.mouse = mouse
    return rig


def start_drag(rig):
    rig.aim()
    for _ in range(10):
        rig.step(make_hand(pinch=0.10), NONE)
    assert rig.ctl.dragging


def test_scroll_entry_keeps_a_refused_drag_release_pending_and_retries_it():
    mouse = RefusingMouse(refusals=10 ** 6)
    rig = rig_with(mouse)
    start_drag(rig)

    rig.step(make_hand(pinch=0.10), scroll("NONE"))               # enter scroll mode
    assert not rig.ctl.dragging
    assert rig.ctl.release_pending, "the refused release must not be forgotten"
    assert len(mouse.kinds("up")) == 3                              # same 3 attempts as a normal drop

    rig.step(make_hand(pinch=0.10), scroll("NONE"))
    assert len(mouse.kinds("up")) == 4                              # one retry per frame
    assert rig.ctl.release_pending

    mouse.refusals = 0
    rig.step(make_hand(pinch=0.10), scroll("NONE"))
    assert not rig.ctl.release_pending
    ups = len(mouse.kinds("up"))
    rig.step(make_hand(pinch=0.10), scroll("NONE"))
    assert len(mouse.kinds("up")) == ups                            # resolved: no more retries


def test_no_new_action_starts_while_the_scroll_entry_release_is_pending():
    mouse = RefusingMouse(refusals=10 ** 6)
    rig = rig_with(mouse)
    start_drag(rig)
    rig.step(make_hand(pinch=0.10), scroll("NONE"))
    assert rig.ctl.release_pending

    for _ in range(3):                                              # back to pointing, hand open
        rig.step(open_hand(), MOVE)
    for _ in range(3):
        rig.step(make_hand(pinch=0.10), MOVE)
    rig.step(make_hand(pinch=0.90), MOVE)
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), MOVE)
    rig.step(make_hand(middle_pinch=0.60), MOVE)
    assert not rig.mouse.kinds("click")
    assert not rig.mouse.kinds("right_click")
    assert len(rig.mouse.kinds("down")) == 1        # only the original drag's press


# ======================================================= 4.2 right pinch gate

def test_the_right_pinch_is_blocked_while_a_left_release_is_pending():
    mouse = RefusingMouse(refusals=10 ** 6)
    rig = rig_with(mouse)
    start_drag(rig)
    rig.step(make_hand(pinch=0.90), NONE)                           # drop: release refused
    assert rig.ctl.release_pending and not rig.ctl.dragging

    for _ in range(3):
        rig.step(open_hand(), MOVE)
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), MOVE)
    assert not rig.ctl.right_pinching
    rig.step(make_hand(middle_pinch=0.60), MOVE)
    assert not mouse.kinds("right_click")

    mouse.refusals = 0                                              # Windows accepts it now
    rig.step(open_hand(), MOVE)
    assert not rig.ctl.release_pending
    for _ in range(8):
        rig.step(open_hand(), MOVE)
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), MOVE)
    rig.step(make_hand(middle_pinch=0.60), MOVE)
    assert len(mouse.kinds("right_click")) == 1                     # works again


class HeldMouse(FakeMouse):
    """FakeMouse like SendInputMouse: reports buttons whose release is unresolved."""

    def __init__(self, held=(), heals_after=None):
        super().__init__()
        self.held = set(held)
        self.heals_after = heals_after
        self.release_calls = 0

    def buttons_held(self):
        return set(self.held)

    def release_buttons(self):
        self.release_calls += 1
        if self.heals_after is not None and self.release_calls >= self.heals_after:
            self.held.clear()
        return not self.held


def test_the_controller_never_presses_while_the_adapter_holds_a_button():
    mouse = HeldMouse(held={"right"})
    rig = rig_with(mouse)
    assert not rig.ctl.input_safe_to_press
    rig.aim()
    for _ in range(3):
        rig.step(make_hand(pinch=0.10), MOVE)
    rig.step(make_hand(pinch=0.90), MOVE)
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), MOVE)
    rig.step(make_hand(middle_pinch=0.60), MOVE)
    assert not mouse.kinds("click") and not mouse.kinds("right_click")
    assert mouse.release_calls > 0, "the controller retries the adapter's release every frame"


def test_the_controller_resumes_once_the_adapter_has_released_the_button():
    mouse = HeldMouse(held={"left"}, heals_after=3)
    rig = rig_with(mouse)
    rig.aim()
    for _ in range(2):
        rig.step(open_hand(), MOVE)
    assert rig.ctl.input_safe_to_press
    for _ in range(2):
        rig.step(make_hand(pinch=0.10), NONE)
    rig.step(make_hand(pinch=0.90), NONE)
    assert len(mouse.kinds("click")) == 1


def test_a_right_click_is_not_sent_when_a_button_became_unresolved_during_the_pinch():
    mouse = HeldMouse()
    rig = rig_with(mouse)
    rig.aim()
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), MOVE)
    assert rig.ctl.right_pinching
    mouse.held.add("left")                                          # a release got refused meanwhile
    rig.step(make_hand(middle_pinch=0.60), MOVE)
    assert not mouse.kinds("right_click")


def test_a_mouse_without_buttons_held_is_treated_as_safe():
    rig = Rig()
    assert rig.ctl.input_safe_to_press


# ================================================================ 4.3 SendInput

class HeldUser32(FakeUser32):
    """The first click batch inserts only the press; lone releases are refused until healed."""

    def __init__(self):
        super().__init__()
        self.calls = []
        self.heal = False
        self.first = True

    def SendInput(self, count, events, size):
        flags = [events[i].mi.dwFlags for i in range(count)]
        self.calls.append(flags)
        if self.first and count == 2:
            self.first = False
            inserted = 1
        elif (
            not self.heal and count == 1
            and flags[0] in (win_input.MOUSEEVENTF_LEFTUP, win_input.MOUSEEVENTF_RIGHTUP)
        ):
            inserted = 0
        else:
            inserted = count
        for i in range(inserted):
            self.sent.append(events[i].mi)
        return inserted


def test_sendinput_stops_moving_and_pressing_while_a_release_is_unresolved():
    api = HeldUser32()
    mouse = win_input.SendInputMouse(user32=api)
    assert mouse.click() is False
    assert mouse.buttons_held() == {"left"}

    before = len(api.calls)
    assert mouse.right_click() is False
    assert mouse.click() is False
    assert mouse.down() is False
    mouse.move(5, 5)

    new_calls = api.calls[before:]
    bad = win_input.MOUSEEVENTF_MOVE | win_input.MOUSEEVENTF_LEFTDOWN | win_input.MOUSEEVENTF_RIGHTDOWN
    for flags in new_calls:
        assert flags == [win_input.MOUSEEVENTF_LEFTUP], flags       # only release retries
        assert not (flags[0] & bad)
    assert mouse.buttons_held() == {"left"}

    api.heal = True                                                 # Windows accepts it again
    mouse.move(5, 5)
    assert mouse.buttons_held() == set()
    assert api.calls[-1][0] & win_input.MOUSEEVENTF_MOVE            # and the move went through
    assert mouse.click() is True


def test_sendinput_up_still_goes_through_while_a_release_is_unresolved():
    api = HeldUser32()
    mouse = win_input.SendInputMouse(user32=api)
    mouse.click()
    api.heal = True
    assert mouse.up() is True
    assert mouse.buttons_held() == set()


def test_backends_declare_whether_they_acknowledge_input():
    assert win_input.SendInputMouse.acknowledges_input is True
    assert win_input.WindowsMouse.acknowledges_input is False


# ================================================================== 3.3 watchdog

class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def make_ctl(mouse=None, clock=None, **cfg):
    mouse = mouse or FakeMouse()
    clock = clock or Clock()
    ctl = PointerController(mouse, FakeEngine(), SCREEN, PointerConfig(**cfg), clock=clock)
    return ctl, mouse, clock


def frame(ctl, clock, hand, result=MOVE, dt=1 / 30, fist=False):
    clock.t += dt
    return ctl.update(hand, result, lambda: fist, W, H, clock.t, dt)


def start_drag_on(ctl, clock):
    for _ in range(6):
        frame(ctl, clock, make_hand())
    for _ in range(10):
        frame(ctl, clock, make_hand(pinch=0.10), NONE)
    assert ctl.dragging


def test_the_watchdog_releases_a_drag_when_the_loop_stops_servicing_the_controller():
    ctl, mouse, clock = make_ctl()
    start_drag_on(ctl, clock)

    clock.t += 0.5
    assert ctl.watchdog_check(stale_after=1.0) is False             # not stale yet
    assert not mouse.kinds("up")

    clock.t += 1.0                                                  # 1.5 s without service
    assert ctl.watchdog_check(stale_after=1.0) is True
    assert len(mouse.kinds("up")) == 1
    assert not ctl.dragging and not ctl.pinching
    assert ctl.watchdog_trips == 1

    assert ctl.watchdog_check(stale_after=1.0) is False             # fires once, not repeatedly
    assert len(mouse.kinds("up")) == 1


def test_after_a_watchdog_release_the_hand_must_open_before_it_can_act_again():
    ctl, mouse, clock = make_ctl()
    start_drag_on(ctl, clock)
    clock.t += 2.0
    ctl.watchdog_check(stale_after=1.0)

    for _ in range(5):                                              # loop resumes, still pinched
        frame(ctl, clock, make_hand(pinch=0.10), NONE)
    assert not ctl.pinching and not ctl.dragging
    assert len(mouse.kinds("down")) == 1                            # no new drag

    frame(ctl, clock, make_hand(pinch=0.90), NONE)                  # opens
    for _ in range(2):
        frame(ctl, clock, make_hand(pinch=0.10), NONE)
    frame(ctl, clock, make_hand(pinch=0.90), NONE)
    assert len(mouse.kinds("click")) == 1                           # fresh pinch works


def test_the_watchdog_does_nothing_when_nothing_is_active_or_the_loop_is_recent():
    ctl, mouse, clock = make_ctl()
    for _ in range(3):
        frame(ctl, clock, make_hand())
    clock.t += 30.0
    assert ctl.watchdog_check(stale_after=1.0) is False             # idle: nothing to release
    assert not mouse.events[-1:] or mouse.events[-1][0] == "move"
    assert not mouse.kinds("up") and not mouse.kinds("click")

    start_drag_on(ctl, clock)
    clock.t += 0.9
    assert ctl.watchdog_check(stale_after=1.0) is False
    assert ctl.dragging


def test_the_watchdog_abandons_a_stalled_pinch_or_right_pinch_without_a_click():
    ctl, mouse, clock = make_ctl()
    for _ in range(6):
        frame(ctl, clock, make_hand())
    frame(ctl, clock, make_hand(pinch=0.10), NONE)
    assert ctl.pinching
    clock.t += 3.0
    assert ctl.watchdog_check(stale_after=1.0) is True
    assert not ctl.pinching and not mouse.kinds("click")

    ctl2, mouse2, clock2 = make_ctl()
    for _ in range(6):
        frame(ctl2, clock2, make_hand())
    for _ in range(3):
        frame(ctl2, clock2, make_hand(middle_pinch=0.10))
    assert ctl2.right_pinching
    clock2.t += 3.0
    assert ctl2.watchdog_check(stale_after=1.0) is True
    assert not ctl2.right_pinching and ctl2.right_anchor is None
    frame(ctl2, clock2, make_hand(middle_pinch=0.60))               # opening later
    assert not mouse2.kinds("right_click")


def test_a_refused_release_in_the_watchdog_stays_pending_and_is_retried_by_the_loop():
    mouse = RefusingMouse(refusals=10 ** 6)
    ctl, _, clock = make_ctl(mouse=mouse)
    start_drag_on(ctl, clock)
    clock.t += 2.0
    assert ctl.watchdog_check(stale_after=1.0) is True
    assert ctl.release_pending
    mouse.refusals = 0
    frame(ctl, clock, make_hand())
    assert not ctl.release_pending


def test_the_watchdog_does_not_run_while_the_controller_is_inside_update():
    ctl, mouse, clock = make_ctl()
    start_drag_on(ctl, clock)
    clock.t += 5.0
    with ctl._lock:                                                 # the loop is mid-update
        result = {}

        def attempt():
            result["tripped"] = ctl.watchdog_check(stale_after=1.0)

        worker = threading.Thread(target=attempt)
        worker.start()
        worker.join(timeout=2.0)
        assert not worker.is_alive()                                # never blocks the loop
    assert result["tripped"] is False
    assert not mouse.kinds("up")


class SlowMouse(FakeMouse):
    """down() takes a while; up() records whether it ran in the middle of it."""

    def __init__(self):
        super().__init__()
        self.busy = False
        self.overlap = False

    def down(self):
        self.busy = True
        time.sleep(0.05)
        self.events.append(("down",))
        self.busy = False

    def up(self):
        if self.busy:
            self.overlap = True
        self.events.append(("up",))


class BlockingUp(FakeMouse):
    """up() waits inside the mouse call, as a slow Windows call would."""

    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.gate = threading.Event()

    def up(self):
        self.entered.set()
        self.gate.wait(3.0)
        self.events.append(("up",))


def test_the_watchdog_cannot_release_again_while_the_loop_is_inside_a_mouse_call():
    mouse = BlockingUp()
    ctl, _, clock = make_ctl(mouse=mouse)
    start_drag_on(ctl, clock)

    loop = threading.Thread(target=lambda: frame(ctl, clock, make_hand(pinch=0.90), NONE))
    loop.start()                                                    # the drop: up() blocks
    assert mouse.entered.wait(2.0)
    clock.t += 10.0                                                 # looks stale from outside
    assert ctl.watchdog_check(stale_after=1.0) is False
    mouse.gate.set()
    loop.join(timeout=3.0)
    assert len(mouse.kinds("up")) == 1, "the watchdog must not send a second release"


def test_the_watchdog_thread_never_interleaves_with_a_press_in_progress():
    mouse = SlowMouse()
    ctl, _, clock = make_ctl(mouse=mouse)
    always_stale = Clock()
    always_stale.t = 10 ** 6
    import watchdog
    dog = watchdog.Watchdog(ctl, stale_after=0.5, interval=0.001, clock=always_stale)
    dog.start()
    try:
        for _ in range(6):
            frame(ctl, clock, make_hand())
        for _ in range(12):
            frame(ctl, clock, make_hand(pinch=0.10), NONE)
            time.sleep(0.002)
    finally:
        dog.stop()
    assert mouse.overlap is False


def test_the_watchdog_thread_releases_a_stalled_drag_and_stops_cleanly():
    import watchdog
    ctl, mouse, clock = make_ctl()
    start_drag_on(ctl, clock)
    dog = watchdog.Watchdog(ctl, stale_after=0.5, interval=0.005, clock=clock)
    dog.start()
    try:
        clock.t += 5.0                                              # the loop stalls
        deadline = time.monotonic() + 3.0
        while not mouse.kinds("up") and time.monotonic() < deadline:
            time.sleep(0.005)
    finally:
        dog.stop()
    assert len(mouse.kinds("up")) == 1
    assert dog.trips == 1
    assert not dog.running
    dog.stop()                                                      # stopping twice is fine


def test_the_watchdog_thread_survives_an_error_in_the_check():
    import watchdog

    class Flaky:
        def __init__(self):
            self.calls = 0

        def watchdog_check(self, now=None, stale_after=1.0):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("boom")
            return False

    logged = []
    flaky = Flaky()
    dog = watchdog.Watchdog(flaky, stale_after=0.5, interval=0.005, log=logged.append)
    dog.start()
    try:
        deadline = time.monotonic() + 3.0
        while flaky.calls < 3 and time.monotonic() < deadline:
            time.sleep(0.005)
    finally:
        dog.stop()
    assert flaky.calls >= 3 and any("boom" in str(m) for m in logged)


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf"), 0.1])
def test_watchdog_seconds_rejects_unusable_values(value):
    import main
    with pytest.raises(ValueError):
        main.check_watchdog_seconds(value)


def test_watchdog_seconds_default_zero_disables_and_normal_values_pass():
    import main
    assert main.build_parser().parse_args([]).watchdog_seconds == 1.0
    assert main.check_watchdog_seconds(1.5) == 1.5
    assert main.check_watchdog_seconds(None) is None
    assert main.make_watchdog(object(), None) is None


# ================================================================== 4.4 labelled

def test_backend_notice_says_pyautogui_is_best_effort_and_sendinput_is_not():
    import main

    class Pg:
        acknowledges_input = False

    class Si:
        acknowledges_input = True

    assert "best-effort" in main.backend_notice(Pg()).lower()
    assert main.backend_notice(Si()) is None
    assert main.backend_notice(object()) is None                    # unknown fake: say nothing


# ============================================================ 4.5 trace content

def test_the_trace_records_what_the_backend_answered_for_every_event():
    import trace_log

    class Answers(FakeMouse):
        def up(self):
            super().up()
            return False

        def click(self):
            super().click()
            return True

        def right_click(self):
            super().right_click()

    traced = trace_log.TracingMouse(Answers())
    traced.up()
    traced.click()
    traced.right_click()
    moves, events = traced.take()
    assert [e.split("@")[0] for e in events] == ["up", "click", "right_click"]
    assert traced.last_results == ["REFUSED", "ok", "unknown"]


def test_the_trace_records_an_exception_and_still_raises_it():
    import trace_log

    class Broken(FakeMouse):
        def click(self):
            raise PermissionError("denied")

    traced = trace_log.TracingMouse(Broken())
    with pytest.raises(PermissionError):
        traced.click()
    traced.take()
    assert traced.last_results == ["ERR:PermissionError"]


def test_the_trace_forwards_the_adapter_state():
    import trace_log

    held = HeldMouse(held={"left"}, heals_after=2)
    traced = trace_log.TracingMouse(held)
    assert traced.buttons_held() == {"left"}
    assert traced.release_buttons() is False
    assert traced.release_buttons() is True
    assert traced.buttons_held() == set()
    assert traced.acknowledges_input is None                        # the wrapped one does not say
    plain = trace_log.TracingMouse(FakeMouse())
    assert plain.buttons_held() == set()
    assert plain.release_buttons() is True

    class Declares(FakeMouse):
        acknowledges_input = False

    assert trace_log.TracingMouse(Declares()).acknowledges_input is False


def test_trace_columns_are_named_for_what_they_hold():
    import trace_log

    cols = trace_log.COLUMNS
    assert "handedness_score" in cols and "score" not in cols
    for name in ("kind", "stable", "results", "release_pending", "held", "proc_ms"):
        assert name in cols


class Frames:
    """Camera that alternates scripted success / failure."""

    def __init__(self, pattern):
        self.pattern = list(pattern)
        self.n = 0
        self.last_capture_time = 0

    def read_frame(self, timeout=0.1):
        import numpy as np
        ok = self.pattern[self.n] if self.n < len(self.pattern) else True
        self.n += 1
        return (True, np.zeros((480, 640, 3), dtype="uint8")) if ok else (False, None)


def test_no_frame_iterations_are_recorded_and_marked(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    import main
    import trace_log
    from test_main_loop import Clock as LoopClock, ScriptedRecognizer, ScriptedTracker

    class StopAfter:
        def __init__(self, frames):
            self.n, self.frames = 0, frames

        def poll(self):
            self.n += 1
            return ["stop"] if self.n > self.frames else []

    pattern = [True, False, False, True, False]
    fake = FakeMouse()
    traced = trace_log.TracingMouse(fake)
    from cursor_filter import PythonCursorEngine
    ctl = PointerController(traced, PythonCursorEngine(clock=lambda: 0.0), (1920, 1080), PointerConfig())
    path = tmp_path / "t.csv"
    trace = trace_log.FrameTrace(path, traced)
    try:
        main.run_loop(
            Frames(pattern), ScriptedTracker([[make_hand()]] * 2),
            ScriptedRecognizer([GestureResult("MOVE")] * 2), ctl, StopAfter(len(pattern)),
            show=lambda f: False, clock=LoopClock(), sleep=lambda s: None, trace=trace,
        )
    finally:
        trace.close()

    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    assert [r["kind"] for r in rows] == ["frame", "no_frame", "no_frame", "frame", "no_frame"]
    assert rows[1]["hand"] == "0" and rows[1]["label"] in ("HOLD", "NO HAND")
    assert rows[0]["handedness_score"] != ""
    assert rows[0]["stable"] == "MOVE"
    assert float(rows[0]["proc_ms"]) >= 0.0


def test_the_trace_meta_file_names_the_backend_and_the_configuration(tmp_path):
    import trace_log

    path = tmp_path / "t.csv"
    trace = trace_log.FrameTrace(
        path, trace_log.TracingMouse(FakeMouse()),
        meta={"backend": "pyautogui", "acknowledges_input": False, "config": {"hold_threshold": 0.25}},
    )
    trace.close()
    meta = json.loads(Path(str(path) + ".meta.json").read_text(encoding="utf-8"))
    assert meta["backend"] == "pyautogui" and meta["acknowledges_input"] is False
    assert meta["config"]["hold_threshold"] == 0.25
    assert meta["columns"] == list(trace_log.COLUMNS)

    plain = tmp_path / "p.csv"
    trace_log.FrameTrace(plain, trace_log.TracingMouse(FakeMouse())).close()
    assert not Path(str(plain) + ".meta.json").exists()


# ================================================================ 4.6 validation

@pytest.mark.parametrize("bad", [
    {"lost_grace": float("nan")},
    {"lost_grace": float("inf")},
    {"lost_grace": -0.1},
    {"scroll_ticks_per_sec": float("nan")},
    {"scroll_ticks_per_sec": float("inf")},
    {"scroll_ticks_per_sec": 0.0},
    {"scroll_ticks_per_sec": -1.0},
    {"scroll_speed": 0},
    {"hscroll_speed": 0},
    {"scroll_speed": float("nan")},
    {"hscroll_speed": float("inf")},
    {"scroll_speed": 1.5},
    {"hscroll_speed": 240.5},
    {"scroll_speed": True},
    {"scroll_speed": 10 ** 9},
    {"hscroll_speed": -(10 ** 9)},
    {"scroll_speed": "200"},
])
def test_non_finite_or_out_of_range_time_and_scroll_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        PointerConfig(**bad)


@pytest.mark.parametrize("good", [
    {"lost_grace": 0.0},
    {"lost_grace": 1.0},
    {"scroll_ticks_per_sec": 12.5},
    {"scroll_speed": 120},
    {"scroll_speed": -200},             # reversed ("natural") scrolling stays possible
    {"hscroll_speed": 60},              # a fraction of a notch is valid for high-resolution wheels
])
def test_sensible_settings_are_still_accepted(good):
    PointerConfig(**good)


def test_defaults_are_unchanged():
    cfg = PointerConfig()
    assert (cfg.scroll_speed, cfg.hscroll_speed, cfg.scroll_ticks_per_sec) == (200, 240, 6.0)
    assert cfg.lost_grace == 0.20 and cfg.right_pinch_timeout == 1.0


# ======================================== right click: fist on the release frame

def clean_right_pinch_then_open_as_fist(rig):
    rig.aim()
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), MOVE)                # a clean start
    assert rig.ctl.right_pinching
    rig.step(make_hand(middle_pinch=0.60), MOVE, fist=True)         # opens, still fist-like


def test_a_clean_right_pinch_that_opens_as_a_fist_still_clicks_by_default():
    rig = Rig()
    clean_right_pinch_then_open_as_fist(rig)
    assert len(rig.mouse.kinds("right_click")) == 1


def test_the_old_release_fist_guard_is_still_available():
    rig = Rig(right_release_fist_guard=True)
    clean_right_pinch_then_open_as_fist(rig)
    assert not rig.mouse.kinds("right_click")


def test_a_fist_still_never_starts_a_right_pinch_with_the_new_default():
    rig = Rig()
    rig.aim()
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), NONE, fist=True)
    assert not rig.ctl.right_pinching
    rig.step(make_hand(middle_pinch=0.60), NONE, fist=True)
    assert not rig.mouse.kinds("right_click")


def test_the_right_pinch_timeout_can_be_changed_from_the_command_line():
    import main
    args = main.build_parser().parse_args(["--right-pinch-timeout", "2.5", "--right-release-fist-guard"])
    cfg = main.config_from_args(args)
    assert cfg.right_pinch_timeout == 2.5 and cfg.right_release_fist_guard is True
    default = main.config_from_args(main.build_parser().parse_args([]))
    assert default.right_pinch_timeout == 1.0 and default.right_release_fist_guard is False


def test_a_long_right_pinch_clicks_with_a_longer_timeout():
    rig = Rig(right_pinch_timeout=3.0)
    rig.aim()
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), MOVE)
    for _ in range(60):                                             # 2 s held (trace: 1.07-4.27 s)
        rig.step(make_hand(middle_pinch=0.10), MOVE)
    rig.step(make_hand(middle_pinch=0.60), MOVE)
    assert len(rig.mouse.kinds("right_click")) == 1

    short = Rig()                                                   # default 1.0 s keeps its behaviour
    short.aim()
    for _ in range(63):
        short.step(make_hand(middle_pinch=0.10), MOVE)
    short.step(make_hand(middle_pinch=0.60), MOVE)
    assert not short.mouse.kinds("right_click")
