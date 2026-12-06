"""Regression tests for the defects confirmed by the feature-branch audit.

Each test names the audit item it covers (4.2 ownership, 4.3 confirmation,
4.5 double-click target, 4.6 hand validity, 4.7 scroll recovery, 4.8 wheel
units, 4.9 SendInput results) plus the separately tunable right-click lookback.
Defaults that were not measured on a real hand keep the old behaviour; the
tests for those pass the setting explicitly.
"""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import win_input  # noqa: E402
from gesture_recognizer import GestureRecognizer  # noqa: E402
from hand_tracker import Hand, hand_is_plausible  # noqa: E402
from pointer_controller import PointerConfig  # noqa: E402
from test_double_click import AIM_A, AIM_B, POS_A, POS_B, click_positions, quick_pinch  # noqa: E402
from test_pointer_controller import MOVE, NONE, Rig, make_hand, scroll  # noqa: E402
from test_sendinput import FakeUser32  # noqa: E402


def non_move(rig):
    return [e[0] for e in rig.mouse.events if e[0] != "move"]


# ---------------------------------------------------------------- 4.2 ownership

def test_left_pinch_cannot_take_over_while_the_right_pinch_is_held():
    rig = Rig()
    rig.aim()
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), MOVE)
    assert rig.ctl.right_pinching

    for _ in range(3):                      # thumb-index closes too, right still held
        rig.step(make_hand(pinch=0.20, middle_pinch=0.10), MOVE)
    assert rig.ctl.right_pinching and not rig.ctl.pinching

    rig.step(make_hand(pinch=0.90, middle_pinch=0.60), MOVE)
    assert non_move(rig) == ["right_click"]          # exactly one, and it is the right one


def test_when_both_pinches_start_in_the_same_frame_the_left_one_wins_and_only_one_fires():
    rig = Rig()
    rig.aim()
    for _ in range(3):
        rig.step(make_hand(pinch=0.20, middle_pinch=0.10), MOVE)
    assert rig.ctl.pinching and not rig.ctl.right_pinching
    rig.step(make_hand(pinch=0.90, middle_pinch=0.60), MOVE)
    assert non_move(rig) == ["click"]


def test_the_left_pinch_works_again_once_the_right_pinch_has_opened():
    rig = Rig()
    rig.aim()
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), MOVE)
    rig.step(make_hand(middle_pinch=0.60), MOVE)     # right click fires
    for _ in range(8):                               # let the settle hold pass
        rig.step(make_hand(), MOVE)
    for _ in range(2):
        rig.step(make_hand(pinch=0.10), NONE)
    rig.step(make_hand(pinch=0.90), NONE)
    assert non_move(rig) == ["right_click", "click"]


# ------------------------------------------------------- 4.3 pinch confirmation

def test_one_noisy_frame_clicks_by_default_as_before():
    rig = Rig()
    rig.aim()
    rig.step(make_hand(pinch=0.10), NONE)
    rig.step(make_hand(pinch=0.90), NONE)
    assert non_move(rig) == ["click"]


def test_confirmation_frames_reject_a_single_noisy_pinch_frame():
    rig = Rig(pinch_confirm_frames=3)
    rig.aim()
    rig.step(make_hand(pinch=0.10), NONE)            # one bad frame
    rig.step(make_hand(pinch=0.90), NONE)
    assert non_move(rig) == []

    for _ in range(3):                               # a real pinch
        rig.step(make_hand(pinch=0.10), NONE)
    assert rig.ctl.pinching
    rig.step(make_hand(pinch=0.90), NONE)
    assert non_move(rig) == ["click"]


def test_confirmation_counts_consecutive_frames_only():
    rig = Rig(pinch_confirm_frames=3)
    rig.aim()
    for ratio in (0.10, 0.10, 0.60, 0.10, 0.10):
        rig.step(make_hand(pinch=ratio), NONE)
    assert not rig.ctl.pinching


def test_right_pinch_also_needs_its_confirmation_frames():
    rig = Rig(pinch_confirm_frames=3)
    rig.aim()
    rig.step(make_hand(middle_pinch=0.10), MOVE)
    rig.step(make_hand(middle_pinch=0.60), MOVE)
    assert non_move(rig) == [] and not rig.ctl.right_pinching
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), MOVE)
    assert rig.ctl.right_pinching
    rig.step(make_hand(middle_pinch=0.60), MOVE)
    assert non_move(rig) == ["right_click"]


def test_a_left_pinch_being_confirmed_keeps_priority_over_a_right_pinch():
    rig = Rig(pinch_confirm_frames=2)
    rig.aim()
    rig.step(make_hand(pinch=0.20, middle_pinch=0.10), NONE)   # left counting: 1 of 2
    assert not rig.ctl.right_pinching
    rig.step(make_hand(pinch=0.20, middle_pinch=0.10), NONE)
    assert rig.ctl.pinching and not rig.ctl.right_pinching


@pytest.mark.parametrize("bad", [0, -1])
def test_confirmation_frames_must_be_positive(bad):
    with pytest.raises(ValueError):
        PointerConfig(pinch_confirm_frames=bad)


# ------------------------------------------------ 4.5 double-click target rule

def test_second_click_far_from_the_first_lands_where_the_user_aimed():
    rig = Rig(release_glide_seconds=0.0)
    rig.aim(tip=AIM_A, frames=6)
    quick_pinch(rig, AIM_A)
    rig.aim(tip=AIM_B, frames=8)                     # a different target, inside 0.4 s
    quick_pinch(rig, AIM_B)
    assert click_positions(rig) == [POS_A, POS_B]    # no silent redirect to A


def test_second_click_close_to_the_first_is_snapped_so_windows_sees_a_double_click():
    near = (AIM_A[0] + 0.005, AIM_A[1])              # about 10 px away
    rig = Rig()
    rig.aim(tip=AIM_A, frames=6)
    quick_pinch(rig, AIM_A)
    rig.aim(tip=near, frames=8)
    quick_pinch(rig, near)
    assert click_positions(rig) == [POS_A, POS_A]


def test_snap_distance_is_configurable_and_zero_means_exact_only():
    near = (AIM_A[0] + 0.005, AIM_A[1])
    rig = Rig(double_click_snap_px=0.0)
    rig.aim(tip=AIM_A, frames=6)
    quick_pinch(rig, AIM_A)
    rig.aim(tip=near, frames=8)
    quick_pinch(rig, near)
    first, second = click_positions(rig)
    assert first == POS_A and second != POS_A


def test_a_far_second_pinch_starts_a_new_pair_instead_of_being_swallowed():
    rig = Rig(release_glide_seconds=0.0)
    rig.aim(tip=AIM_A, frames=6)
    quick_pinch(rig, AIM_A)
    rig.aim(tip=AIM_B, frames=8)
    quick_pinch(rig, AIM_B)
    rig.aim(tip=AIM_B, frames=3)
    quick_pinch(rig, AIM_B)                          # pairs with the B click
    assert click_positions(rig) == [POS_A, POS_B, POS_B]


@pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf])
def test_snap_distance_validation(bad):
    with pytest.raises(ValueError):
        PointerConfig(double_click_snap_px=bad)


# ------------------------------------------------------- 4.7 scroll recovery

def test_one_delayed_frame_cannot_create_a_scroll_burst():
    rig = Rig()
    rig.step(make_hand(), scroll("UP"))              # 0.2 of a tick so far
    rig.mouse.events.clear()
    rig.t += 1.0
    rig.ctl.update(make_hand(), scroll("UP"), lambda: False, 640, 480, rig.t, 1.0)
    assert rig.mouse.kinds("scroll") == []


def test_scroll_speed_at_a_normal_frame_rate_is_unchanged():
    rig = Rig()
    for _ in range(30):                              # one second at 30 fps
        rig.step(make_hand(), scroll("UP"))
    total = sum(e[1] for e in rig.mouse.kinds("scroll"))
    assert total == 6 * rig.ctl.cfg.scroll_speed     # 6 ticks per second


def test_a_short_tracking_gap_does_not_carry_scroll_progress_across():
    rig = Rig()
    for _ in range(3):
        rig.step(make_hand(), scroll("UP", amount=1.5))   # 0.3 tick per frame: 0.9
    rig.lost(1 / 30)                                       # inside lost_grace
    rig.step(make_hand(), scroll("UP", amount=1.5))
    assert rig.mouse.kinds("scroll") == []


@pytest.mark.parametrize("bad", [0.0, -0.1, math.nan, math.inf])
def test_scroll_max_dt_validation(bad):
    with pytest.raises(ValueError):
        PointerConfig(scroll_max_dt=bad)


def test_rebase_scroll_forgets_the_anchor_but_keeps_the_gesture_state():
    rec = GestureRecognizer()
    rec._scroll_anchor = (0.5, 0.5)
    rec._stable = "SCROLL_MODE"
    rec.rebase_scroll()
    assert rec._scroll_anchor is None
    assert rec._stable == "SCROLL_MODE"


def test_main_loop_rebases_the_scroll_anchor_on_every_frame_without_a_hand():
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    import main
    from cursor_filter import PythonCursorEngine
    from pointer_controller import PointerController
    from test_main_loop import Clock, FakeCamera, ScriptedRecognizer, ScriptedTracker
    from test_pointer_controller import FakeMouse

    class Rec(ScriptedRecognizer):
        rebases = 0

        def rebase_scroll(self):
            Rec.rebases += 1

    class Stop:
        n = 0

        def poll(self):
            Stop.n += 1
            return ["stop"] if Stop.n > 3 else []

    ctl = PointerController(FakeMouse(), PythonCursorEngine(clock=lambda: 0.0),
                            (1920, 1080), PointerConfig())
    main.run_loop(
        FakeCamera([True, True, True]), ScriptedTracker([[make_hand()], [], []]),
        Rec([MOVE]), ctl, Stop(), show=lambda f: False, clock=Clock(), sleep=lambda s: None,
    )
    assert Rec.rebases == 2


# ------------------------------------------------------------ 4.8 wheel units

def test_horizontal_ticks_use_the_configured_units_not_a_hidden_constant():
    rig = Rig(hscroll_speed=300)
    for _ in range(6):
        rig.step(make_hand(), scroll("RIGHT"))
    assert rig.mouse.hscroll_units and set(rig.mouse.hscroll_units) == {300}


def test_default_horizontal_units_keep_the_previous_two_notches():
    assert PointerConfig().hscroll_speed == 240


def test_sendinput_horizontal_wheel_honours_units_per_tick():
    api = FakeUser32()
    mouse = win_input.SendInputMouse(user32=api)
    mouse.hscroll("RIGHT", ticks=2, units_per_tick=300)
    mouse.hscroll("LEFT", ticks=1, units_per_tick=300)
    assert api.sent[0].mouseData == 600
    assert api.sent[1].mouseData == (-300) & 0xFFFFFFFF


def test_sendinput_horizontal_wheel_default_is_unchanged():
    api = FakeUser32()
    win_input.SendInputMouse(user32=api).hscroll("RIGHT", ticks=1)
    assert api.sent[0].mouseData == 240


@pytest.mark.parametrize("field", ["hscroll_speed"])
def test_hscroll_speed_must_be_non_zero(field):
    with pytest.raises(ValueError):
        PointerConfig(**{field: 0})


# --------------------------------------------------------- 4.9 SendInput results

class CountingUser32(FakeUser32):
    def __init__(self, accept=None, **kw):
        super().__init__(**kw)
        self.calls = []
        self.accept = accept            # None = accept all, else inserted count

    def SendInput(self, count, events, size):
        self.calls.append(count)
        inserted = count if self.accept is None else min(count, self.accept)
        for i in range(inserted):
            self.sent.append(events[i].mi)
        return inserted


def test_a_click_is_one_ordered_batch_of_press_and_release():
    api = CountingUser32()
    mouse = win_input.SendInputMouse(user32=api)
    mouse.click()
    mouse.right_click()
    assert api.calls == [2, 2]
    assert [e.dwFlags for e in api.sent] == [
        win_input.MOUSEEVENTF_LEFTDOWN, win_input.MOUSEEVENTF_LEFTUP,
        win_input.MOUSEEVENTF_RIGHTDOWN, win_input.MOUSEEVENTF_RIGHTUP,
    ]
    assert mouse.failures == 0


def test_down_and_up_stay_separate_calls_because_a_drag_spans_time():
    api = CountingUser32()
    mouse = win_input.SendInputMouse(user32=api)
    mouse.down()
    mouse.up()
    assert api.calls == [1, 1]


def test_a_rejected_event_is_counted_not_silently_treated_as_success():
    api = CountingUser32(accept=0)
    mouse = win_input.SendInputMouse(user32=api)
    mouse.click()
    mouse.move(5, 5)
    assert mouse.failures == 2


def test_a_partial_insert_is_counted_as_a_failure():
    api = CountingUser32(accept=1)
    mouse = win_input.SendInputMouse(user32=api)
    mouse.right_click()                      # 2 requested, 1 inserted
    assert mouse.failures == 1


def test_successful_input_leaves_the_failure_counter_at_zero():
    api = CountingUser32()
    mouse = win_input.SendInputMouse(user32=api)
    mouse.move(1, 1)
    mouse.scroll(120)
    mouse.hscroll("LEFT")
    assert mouse.failures == 0


# ------------------------------------------------- 4.6 hand validity vs. handedness

def test_by_default_handedness_confidence_does_not_gate_the_hand():
    assert PointerConfig().min_hand_score == 0.0


def test_a_hand_with_uncertain_handedness_but_valid_landmarks_is_usable():
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    import main
    assert main.usable_hand([make_hand(score=0.30)], 0.0) is not None


def test_the_score_gate_still_works_when_asked_for():
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    import main
    assert main.usable_hand([make_hand(score=0.30)], 0.6) is None


def test_hand_is_plausible_rejects_broken_landmarks():
    good = make_hand()
    assert hand_is_plausible(good)

    short = Hand(landmarks=good.landmarks[:20], handedness="Right", score=0.9)
    assert not hand_is_plausible(short)

    nan = list(good.landmarks)
    nan[8] = (math.nan, 0.5, 0.0)
    assert not hand_is_plausible(Hand(tuple(nan), "Right", 0.9))

    inf = list(good.landmarks)
    inf[12] = (0.5, math.inf, 0.0)
    assert not hand_is_plausible(Hand(tuple(inf), "Right", 0.9))

    flat = list(good.landmarks)
    flat[17] = flat[5]                       # zero knuckle width: ratios meaningless
    assert not hand_is_plausible(Hand(tuple(flat), "Right", 0.9))


def test_main_loop_ignores_an_implausible_hand_even_with_no_score_gate():
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    import main
    lm = list(make_hand().landmarks)
    lm[8] = (math.nan, 0.5, 0.0)
    assert main.usable_hand([Hand(tuple(lm), "Right", 0.99)], 0.0) is None


# ------------------------------------------------- right-click lookback setting

def test_right_click_lookback_is_its_own_setting():
    assert PointerConfig().right_anchor_seconds == pytest.approx(0.20)
    for bad in (-0.1, math.nan, math.inf):
        with pytest.raises(ValueError):
            PointerConfig(right_anchor_seconds=bad)


def test_zero_lookback_parks_the_cursor_where_it_is_when_the_pinch_starts():
    rig = Rig(right_anchor_seconds=0.0)
    rig.aim(tip=(0.30, 0.5), frames=10)
    for x in (0.34, 0.38, 0.42, 0.46, 0.50):          # drifting while the fingers close
        rig.step(make_hand((x, 0.5)), MOVE)
    here = rig.mouse.position()
    rig.step(make_hand((0.5, 0.5), middle_pinch=0.10), MOVE)
    assert rig.ctl.right_anchor == here


def test_a_longer_lookback_reaches_further_back_than_the_left_click_window():
    rig = Rig(right_anchor_seconds=0.40, pinch_anchor_seconds=0.20)
    rig.aim(tip=(0.30, 0.5), frames=12)
    for x in (0.34, 0.38, 0.42, 0.46, 0.50, 0.54, 0.58, 0.62, 0.66, 0.70):
        rig.step(make_hand((x, 0.5)), MOVE)
    x_before = rig.mouse.position()[0]               # where the cursor is when the pinch starts
    rig.step(make_hand((0.70, 0.5), middle_pinch=0.10), MOVE)
    assert rig.ctl.right_anchor[0] < x_before - 100  # clearly behind the current spot


def test_the_left_click_anchor_is_unaffected_by_a_longer_right_lookback():
    base = Rig()
    long = Rig(right_anchor_seconds=0.60)
    for rig in (base, long):
        rig.aim(tip=(0.30, 0.5), frames=20)
        for x in (0.34, 0.38, 0.42, 0.46, 0.50, 0.54, 0.58):
            rig.step(make_hand((x, 0.5)), MOVE)
        rig.step(make_hand((0.58, 0.5), pinch=0.10), NONE)
    assert base.ctl.pinch_anchor == long.ctl.pinch_anchor


# ------------------------------------------- 4.9 surfaced in the diagnostics overlay

def test_main_loop_warns_when_the_backend_reports_rejected_input():
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    import main
    from cursor_filter import PythonCursorEngine
    from diagnostics import DiagnosticsState
    from pointer_controller import PointerController
    from test_main_loop import Clock, FakeCamera, ScriptedRecognizer, ScriptedTracker
    from test_pointer_controller import FakeMouse

    mouse = FakeMouse()
    mouse.failures = 0
    ctl = PointerController(mouse, PythonCursorEngine(clock=lambda: 0.0),
                            (1920, 1080), PointerConfig())

    class Stop:
        n = 0

        def poll(self):
            Stop.n += 1
            if Stop.n == 2:
                mouse.failures = 1               # Windows refused something
            return ["stop"] if Stop.n > 3 else []

    diag = DiagnosticsState()
    main.run_loop(
        FakeCamera([True] * 3), ScriptedTracker([[make_hand()]] * 3),
        ScriptedRecognizer([MOVE] * 3), ctl, Stop(), show=lambda f: False,
        clock=Clock(), sleep=lambda s: None, diagnostics=diag,
    )
    assert diag.warning == main.INPUT_REJECTED_WARNING


def test_min_hand_score_flag_defaults_to_off_and_can_restore_the_old_gate():
    import main
    parser = main.build_parser()
    assert main.config_from_args(parser.parse_args([])).min_hand_score == 0.0
    assert main.config_from_args(parser.parse_args(["--min-hand-score", "0.6"])).min_hand_score == 0.6


# ======================================================================
# Fix-verification report (A-E): release continuity, latched ownership,
# right click ends a double-click pair, strict landmark shape, SendInput
# recovery.
# ======================================================================

def _drag_then_hold(rig, tip=(0.7, 0.5), frames=12):
    rig.aim(frames=6)
    for x in (0.5, 0.55, 0.6, 0.65, 0.7):
        rig.step(make_hand((x, 0.5), pinch=0.10), MOVE)
    for _ in range(frames):
        rig.step(make_hand(tip, pinch=0.10), MOVE)


def _positions_after(rig, steps, hand):
    seen = [rig.mouse.position()]
    for _ in range(steps):
        rig.step(hand, MOVE)
        seen.append(rig.mouse.position())
    return seen


# ---- A. the cursor does not jump when a click, drag or right-click hold ends

def test_dropping_a_drag_does_not_teleport_the_cursor():
    rig = Rig()
    _drag_then_hold(rig)
    assert rig.ctl.dragging
    before = rig.mouse.position()
    rig.step(make_hand((0.7, 0.5), pinch=0.90), MOVE)            # the drop
    assert abs(rig.mouse.position()[0] - before[0]) <= 1


def test_after_a_drop_the_cursor_glides_back_to_the_fingertip_in_small_steps():
    rig = Rig()
    _drag_then_hold(rig)
    rig.step(make_hand((0.7, 0.5), pinch=0.90), MOVE)
    xs = [p[0] for p in _positions_after(rig, 14, make_hand((0.7, 0.5)))]
    steps = [abs(b - a) for a, b in zip(xs, xs[1:])]
    assert max(steps) < 120                                      # no teleport, 384 px in total
    assert xs[-1] == 1343                                        # absolute pointing is back


def test_releasing_a_click_does_not_move_the_cursor_to_the_shifted_fingertip():
    rig = Rig()
    rig.aim(frames=6)
    rig.step(make_hand((0.5, 0.5), pinch=0.10), MOVE)
    rig.step(make_hand((0.6, 0.5), pinch=0.10), MOVE)            # pressing shifted the tip
    before = rig.mouse.position()
    rig.step(make_hand((0.6, 0.5), pinch=0.90), MOVE)            # the click
    assert abs(rig.mouse.position()[0] - before[0]) <= 1
    xs = [p[0] for p in _positions_after(rig, 14, make_hand((0.6, 0.5)))]
    assert xs[-1] == 1151                                        # then follows the finger again


def test_the_right_click_settle_ending_does_not_jump_the_cursor():
    rig = Rig()
    rig.aim(frames=6)
    for _ in range(3):
        rig.step(make_hand((0.5, 0.5), middle_pinch=0.10), MOVE)
    rig.step(make_hand((0.7, 0.5), middle_pinch=0.60), MOVE)     # click, fingers moved the tip
    parked = rig.mouse.position()
    xs = [p[0] for p in _positions_after(rig, 20, make_hand((0.7, 0.5)))]
    steps = [abs(b - a) for a, b in zip(xs, xs[1:])]
    assert xs[0] == parked[0] and max(steps) < 120 and xs[-1] == 1343


def test_zero_glide_gives_the_old_immediate_resume():
    rig = Rig(release_glide_seconds=0.0)
    _drag_then_hold(rig)
    before = rig.mouse.position()
    rig.step(make_hand((0.7, 0.5), pinch=0.90), MOVE)
    assert abs(rig.mouse.position()[0] - before[0]) == 384


def test_normal_pointing_is_not_delayed_by_the_glide():
    rig = Rig()
    rig.aim(frames=6)
    rig.step(make_hand((0.6, 0.5)), MOVE)
    assert rig.mouse.position()[0] == 1151                       # exactly the fingertip


@pytest.mark.parametrize("bad", [-0.1, math.nan, math.inf])
def test_release_glide_validation(bad):
    with pytest.raises(ValueError):
        PointerConfig(release_glide_seconds=bad)


# ---- B. a right click ends a pending left double-click pair

def test_a_right_click_between_two_left_clicks_cancels_the_pair():
    near = (0.5 + 0.013, 0.5)                                    # ~25 px: inside the 30 px snap radius
    rig = Rig(double_click_window=3.0, release_glide_seconds=0.0)
    rig.aim(frames=6)
    quick_pinch(rig, (0.5, 0.5))
    first = rig.mouse.kinds("click")[0][1:]
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), MOVE)
    rig.step(make_hand(middle_pinch=0.60), MOVE)                 # right click, inside the window
    rig.aim(tip=near, frames=12)                                 # past the settle hold
    quick_pinch(rig, near)
    second = rig.mouse.kinds("click")[1][1:]
    assert second != first                                       # clicked where aimed, not snapped


def test_without_the_right_click_the_same_two_clicks_do_pair():
    near = (0.5 + 0.013, 0.5)
    rig = Rig(double_click_window=3.0, release_glide_seconds=0.0)
    rig.aim(frames=6)
    quick_pinch(rig, (0.5, 0.5))
    first = rig.mouse.kinds("click")[0][1:]
    rig.aim(tip=near, frames=12)
    quick_pinch(rig, near)
    assert rig.mouse.kinds("click")[1][1:] == first              # control: this pair is snapped


# ---- C. a suppressed pinch must open before it can start

def test_a_right_pinch_that_lost_to_the_left_does_not_fire_when_the_left_opens():
    rig = Rig()
    rig.aim(frames=6)
    for _ in range(3):
        rig.step(make_hand(pinch=0.20, middle_pinch=0.10), MOVE)  # left wins
    rig.step(make_hand(pinch=0.90, middle_pinch=0.10), MOVE)      # left click; right still closed
    for _ in range(3):
        rig.step(make_hand(pinch=0.90, middle_pinch=0.10), MOVE)
    assert not rig.ctl.right_pinching
    rig.step(make_hand(pinch=0.90, middle_pinch=0.60), MOVE)
    assert non_move(rig) == ["click"]


def test_the_suppressed_right_pinch_works_again_after_it_has_opened():
    rig = Rig()
    rig.aim(frames=6)
    for _ in range(3):
        rig.step(make_hand(pinch=0.20, middle_pinch=0.10), MOVE)
    rig.step(make_hand(pinch=0.90, middle_pinch=0.60), MOVE)      # both open
    for _ in range(8):
        rig.step(make_hand(), MOVE)
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), MOVE)
    rig.step(make_hand(middle_pinch=0.60), MOVE)
    assert non_move(rig) == ["click", "right_click"]


def test_a_left_pinch_that_lost_to_the_right_does_not_start_when_the_right_opens():
    rig = Rig()
    rig.aim(frames=6)
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), MOVE)              # right owns the hand
    for _ in range(3):
        rig.step(make_hand(pinch=0.20, middle_pinch=0.10), MOVE)  # left closes, ignored
    rig.step(make_hand(pinch=0.20, middle_pinch=0.60), MOVE)      # right opens: its click
    for _ in range(3):
        rig.step(make_hand(pinch=0.20, middle_pinch=0.60), MOVE)  # left still closed
    assert not rig.ctl.pinching
    rig.step(make_hand(pinch=0.90, middle_pinch=0.60), MOVE)
    assert non_move(rig) == ["right_click"]


# ---- D. landmark shape is validated completely

def _with_point(index, point):
    lm = list(make_hand().landmarks)
    lm[index] = point
    return Hand(tuple(lm), "Right", 0.9)


@pytest.mark.parametrize("point", [
    (0.5, 0.5),                       # missing z
    (0.5, 0.5, math.nan),             # NaN z
    (0.5, 0.5, math.inf),
    (0.5, 0.5, 0.0, 0.0),             # too many coordinates
    ("a", 0.5, 0.0),                  # not numbers
    (None, 0.5, 0.0),
])
def test_a_landmark_must_be_exactly_three_finite_numbers(point):
    assert not hand_is_plausible(_with_point(8, point))


def test_a_normal_hand_is_still_plausible():
    assert hand_is_plausible(make_hand())


# ---- E. SendInput recovers from a partly inserted click

def test_a_click_that_inserted_only_the_press_sends_a_release_and_reports_failure():
    api = CountingUser32(accept=1)
    mouse = win_input.SendInputMouse(user32=api)
    assert mouse.click() is False
    assert api.calls[0] == 2


class RecoveringUser32(CountingUser32):
    """Rejects the first batch after its first event, then accepts everything."""

    def __init__(self):
        super().__init__()
        self.first = True

    def SendInput(self, count, events, size):
        self.calls.append(count)
        inserted = min(count, 1) if self.first and count == 2 else count
        self.first = self.first and count != 2
        for i in range(inserted):
            self.sent.append(events[i].mi)
        return inserted


@pytest.mark.parametrize("name,down,up", [
    ("click", "MOUSEEVENTF_LEFTDOWN", "MOUSEEVENTF_LEFTUP"),
    ("right_click", "MOUSEEVENTF_RIGHTDOWN", "MOUSEEVENTF_RIGHTUP"),
])
def test_a_partial_click_is_completed_with_the_matching_release(name, down, up):
    api = RecoveringUser32()
    mouse = win_input.SendInputMouse(user32=api)
    assert getattr(mouse, name)() is False
    flags = [e.dwFlags for e in api.sent]
    assert flags == [getattr(win_input, down), getattr(win_input, up)]   # never left held
    assert mouse.failures == 1


def test_a_complete_click_reports_success():
    mouse = win_input.SendInputMouse(user32=CountingUser32())
    assert mouse.click() is True and mouse.right_click() is True


def test_down_and_up_report_whether_windows_accepted_them():
    assert win_input.SendInputMouse(user32=CountingUser32()).down() is True
    assert win_input.SendInputMouse(user32=CountingUser32(accept=0)).down() is False
    assert win_input.SendInputMouse(user32=CountingUser32(accept=0)).up() is False


def test_a_rejected_drag_press_is_not_treated_as_a_drag():
    class Refusing(type(Rig().mouse)):
        def down(self):
            self.events.append(("down_refused",))
            return False

    rig = Rig()
    rig.mouse.__class__ = Refusing
    rig.aim(frames=6)
    for _ in range(12):
        rig.step(make_hand(pinch=0.10), MOVE)
    assert not rig.ctl.dragging and not rig.ctl.pinching
    rig.step(make_hand(pinch=0.90), MOVE)
    assert [e[0] for e in rig.mouse.events if e[0] in ("up", "click")] == []   # no stray release or click


# ---- the confirmation setting is reachable from the command line

def test_pinch_confirm_frames_has_a_command_line_flag():
    import main
    parser = main.build_parser()
    assert main.config_from_args(parser.parse_args([])).pinch_confirm_frames == 1
    assert main.config_from_args(parser.parse_args(["--pinch-confirm-frames", "3"])).pinch_confirm_frames == 3


# ======================================================================
# Complete-ZIP verification report: scroll exit, short tracking gaps,
# unresolved button releases, malformed hands reaching the drawing code.
# ======================================================================

# ---- 1. a pinch held through scroll mode must open before it counts again

def test_a_left_pinch_held_through_scroll_mode_does_not_click_when_it_opens():
    rig = Rig()
    rig.aim(frames=6)
    for _ in range(3):
        rig.step(make_hand(pinch=0.10), scroll("UP"))
    for _ in range(3):
        rig.step(make_hand(pinch=0.10), MOVE)          # back to pointing, still closed
    assert not rig.ctl.pinching
    for _ in range(2):
        rig.step(make_hand(pinch=0.90), MOVE)          # opens
    assert non_move(rig) == []


def test_a_right_pinch_held_through_scroll_mode_does_not_click_when_it_opens():
    rig = Rig()
    rig.aim(frames=6)
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), scroll("UP"))
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), MOVE)
    assert not rig.ctl.right_pinching
    for _ in range(2):
        rig.step(make_hand(middle_pinch=0.60), MOVE)
    assert non_move(rig) == []


def test_pinching_right_after_scrolling_with_open_fingers_still_works():
    rig = Rig()
    rig.aim(frames=6)
    for _ in range(3):
        rig.step(make_hand(), scroll("UP"))
    rig.step(make_hand(), MOVE)                        # one open frame re-arms both pinches
    quick_pinch(rig, (0.5, 0.5))
    for _ in range(3):
        rig.step(make_hand(middle_pinch=0.10), MOVE)
    rig.step(make_hand(middle_pinch=0.60), MOVE)
    assert non_move(rig) == ["click", "right_click"]


# ---- 2. a short tracking gap must not teleport the cursor

def _gap_then_return(rig, seconds, tip):
    rig.lost(seconds)
    rig.step(make_hand(tip), MOVE)


def test_a_short_gap_with_the_hand_back_elsewhere_does_not_teleport_the_cursor():
    rig = Rig()
    rig.aim(tip=(0.5, 0.5), frames=6)
    before = rig.mouse.position()
    _gap_then_return(rig, 0.10, (0.9, 0.5))            # inside lost_grace (0.20 s)
    assert abs(rig.mouse.position()[0] - before[0]) <= 1


def test_after_a_short_gap_the_cursor_glides_to_the_returned_hand():
    rig = Rig()
    rig.aim(tip=(0.5, 0.5), frames=6)
    _gap_then_return(rig, 0.10, (0.9, 0.5))
    xs = [p[0] for p in _positions_after(rig, 14, make_hand((0.9, 0.5)))]
    steps = [abs(b - a) for a, b in zip(xs, xs[1:])]
    assert max(steps) <= 160 and xs[-1] == 1727                   # 768 px in ~6 steps, not 1


def test_a_single_dropped_frame_with_a_stationary_hand_changes_nothing():
    rig = Rig()
    rig.aim(tip=(0.5, 0.5), frames=6)
    before = rig.mouse.position()
    _gap_then_return(rig, 1 / 30, (0.5, 0.5))
    assert rig.mouse.position() == before


def test_a_long_confirmed_loss_also_glides_instead_of_jumping():
    rig = Rig()
    rig.aim(tip=(0.5, 0.5), frames=6)
    before = rig.mouse.position()
    _gap_then_return(rig, 0.60, (0.9, 0.5))
    assert abs(rig.mouse.position()[0] - before[0]) <= 1


def test_a_short_gap_does_not_drop_a_drag_in_progress():
    rig = Rig()
    _drag_then_hold(rig)
    assert rig.ctl.dragging
    rig.lost(0.10)
    rig.step(make_hand((0.7, 0.5), pinch=0.10), MOVE)
    assert rig.ctl.dragging and rig.mouse.kinds("up") == []


def test_zero_glide_keeps_the_immediate_return_after_a_gap():
    rig = Rig(release_glide_seconds=0.0)
    rig.aim(tip=(0.5, 0.5), frames=6)
    before = rig.mouse.position()
    _gap_then_return(rig, 0.10, (0.9, 0.5))
    assert abs(rig.mouse.position()[0] - before[0]) == 768


# ---- 3. a rejected button release is never forgotten

class RejectingUp(type(Rig().mouse)):
    """FakeMouse whose release is refused `refusals` times, then accepted."""
    refusals = 10 ** 6

    def up(self):
        self.events.append(("up",))
        if self.refusals > 0:
            type(self).refusals -= 1
            return False
        return True


def _rig_with_refusing_release(refusals):
    class M(RejectingUp):
        pass
    M.refusals = refusals
    rig = Rig()
    rig.mouse.__class__ = M
    return rig, M


def _ups(rig):
    return len(rig.mouse.kinds("up"))


def test_a_refused_drag_release_is_retried_until_windows_accepts_it():
    rig, mouse_cls = _rig_with_refusing_release(refusals=4)
    _drag_then_hold(rig)
    rig.step(make_hand((0.7, 0.5), pinch=0.90), MOVE)            # drop: refused (3 tries)
    assert rig.ctl.release_pending
    rig.step(make_hand((0.7, 0.5), pinch=0.90), MOVE)            # next frame: 4th refusal... then accepted
    rig.step(make_hand((0.7, 0.5), pinch=0.90), MOVE)
    assert not rig.ctl.release_pending
    assert mouse_cls.refusals == 0


def test_no_new_drag_starts_while_a_release_is_still_unresolved():
    rig, _ = _rig_with_refusing_release(refusals=10 ** 6)
    _drag_then_hold(rig)
    rig.step(make_hand((0.7, 0.5), pinch=0.90), MOVE)
    assert rig.ctl.release_pending
    rig.mouse.events.clear()
    for _ in range(12):
        rig.step(make_hand((0.7, 0.5), pinch=0.10), MOVE)         # try to pinch again
    assert rig.mouse.kinds("down") == [] and rig.mouse.kinds("click") == []


def test_shutdown_retries_the_release_and_reports_when_it_cannot_confirm_it():
    rig, _ = _rig_with_refusing_release(refusals=10 ** 6)
    _drag_then_hold(rig)
    before = _ups(rig)
    rig.ctl.release_all()
    assert _ups(rig) - before == 3                                # bounded retries
    assert rig.ctl.release_pending                                # not silently forgotten


def test_shutdown_release_that_is_accepted_leaves_nothing_pending():
    rig = Rig()
    _drag_then_hold(rig)
    rig.ctl.release_all()
    assert not rig.ctl.release_pending and len(rig.mouse.kinds("up")) == 1


def test_tracking_loss_while_the_release_is_refused_keeps_retrying():
    rig, mouse_cls = _rig_with_refusing_release(refusals=10 ** 6)
    _drag_then_hold(rig)
    rig.lost(0.40)                                                # loss confirmed: release_all, refused
    assert rig.ctl.release_pending
    mouse_cls.refusals = 0                                        # Windows accepts again
    rig.lost(0.10)
    assert not rig.ctl.release_pending


class StuckUser32(CountingUser32):
    """Accepts the first event of the first two-event batch, then rejects `rejects` calls."""

    def __init__(self, rejects):
        super().__init__()
        self.rejects = rejects
        self.first = True

    def SendInput(self, count, events, size):
        self.calls.append(count)
        if self.first and count == 2:
            self.first = False
            inserted = 1
        elif self.rejects > 0:
            self.rejects -= 1
            inserted = 0
        else:
            inserted = count
        for i in range(inserted):
            self.sent.append(events[i].mi)
        return inserted


def test_sendinput_retries_a_rejected_recovery_release_a_bounded_number_of_times():
    api = StuckUser32(rejects=10 ** 6)
    mouse = win_input.SendInputMouse(user32=api)
    assert mouse.click() is False
    assert api.calls == [2, 1, 1, 1]                               # batch + 3 bounded retries
    assert mouse.buttons_held() == {"left"}                        # remembered, not forgotten


def test_sendinput_releases_a_remembered_button_on_the_next_call():
    api = StuckUser32(rejects=3)                                   # recovery fails 3 times
    mouse = win_input.SendInputMouse(user32=api)
    mouse.click()
    assert mouse.buttons_held() == {"left"}
    mouse.move(5, 5)                                               # next frame: heals first
    assert mouse.buttons_held() == set()
    assert win_input.MOUSEEVENTF_LEFTUP in [e.dwFlags for e in api.sent]


def test_sendinput_remembers_a_right_button_too():
    api = StuckUser32(rejects=10 ** 6)
    mouse = win_input.SendInputMouse(user32=api)
    mouse.right_click()
    assert mouse.buttons_held() == {"right"}
    api.rejects = 0
    assert mouse.release_buttons() is True
    assert mouse.buttons_held() == set()


def test_a_refused_up_is_remembered_and_an_accepted_one_forgets_it():
    api = CountingUser32(accept=0)
    mouse = win_input.SendInputMouse(user32=api)
    assert mouse.up() is False and mouse.buttons_held() == {"left"}
    api.accept = None
    assert mouse.up() is True and mouse.buttons_held() == set()


def test_a_normal_drag_press_is_not_mistaken_for_a_stuck_button():
    mouse = win_input.SendInputMouse(user32=CountingUser32())
    mouse.down()
    mouse.move(1, 1)                                               # must not release the drag
    assert mouse.buttons_held() == set()
    assert win_input.MOUSEEVENTF_LEFTUP not in [e.dwFlags for e in mouse._user32.sent]


def test_main_loop_warns_while_a_button_release_is_unresolved():
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    import main
    from cursor_filter import PythonCursorEngine
    from diagnostics import DiagnosticsState
    from pointer_controller import PointerController
    from test_main_loop import Clock, FakeCamera, ScriptedRecognizer, ScriptedTracker
    from test_pointer_controller import FakeMouse

    class Refusing(FakeMouse):
        def up(self):
            return False

    ctl = PointerController(Refusing(), PythonCursorEngine(clock=lambda: 0.0),
                            (1920, 1080), PointerConfig())
    ctl.dragging = True
    ctl.release_all()
    assert ctl.release_pending

    class Stop:
        n = 0

        def poll(self):
            Stop.n += 1
            return ["stop"] if Stop.n > 2 else []

    diag = DiagnosticsState()
    main.run_loop(
        FakeCamera([True] * 2), ScriptedTracker([[make_hand()]] * 2),
        ScriptedRecognizer([MOVE] * 2), ctl, Stop(), show=lambda f: False,
        clock=Clock(), sleep=lambda s: None, diagnostics=diag,
    )
    assert diag.warning == main.BUTTON_STUCK_WARNING


# ---- 4. vertical scroll units: both backends hand Windows the same raw wheel units

def test_the_pyautogui_backend_forwards_raw_wheel_units_like_sendinput():
    """pyautogui's Windows _scroll(clicks) sends dwData=clicks unscaled, so the
    two backends already agree. The adapters must keep forwarding the controller's
    value unchanged (no hidden conversion)."""
    src = (Path(__file__).resolve().parents[1] / "python" / "win_input.py").read_text(encoding="utf-8")
    body = src[src.index("class WindowsMouse"):]
    scroll = body[body.index("def scroll"):body.index("def hscroll")]
    assert "self._pg.scroll(units)" in scroll
    api = FakeUser32()
    win_input.SendInputMouse(user32=api).scroll(200)
    assert api.sent[0].mouseData == 200


# ---- 5. malformed hands are rejected before anything draws them

def test_drawing_skips_a_malformed_hand_instead_of_raising():
    pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from hand_tracker import HandTracker
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    bad = [
        Hand(tuple([(0.5, 0.5, 0.0)] * 5), "Right", 0.9),                 # wrong landmark count
        Hand(tuple([(math.nan, 0.5, 0.0)] * 21), "Right", 0.9),           # NaN
        Hand(tuple([(0.5, 0.5)] * 21), "Right", 0.9),                     # no z
    ]
    HandTracker.draw(frame, bad)                                          # must not raise
    assert not frame.any()                                                # nothing drawn


def test_drawing_still_draws_a_good_hand():
    pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from hand_tracker import HandTracker
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    HandTracker.draw(frame, [make_hand()])
    assert frame.any()


def test_the_run_loop_survives_a_malformed_hand_from_the_tracker():
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    import main
    from cursor_filter import PythonCursorEngine
    from hand_tracker import HandTracker
    from pointer_controller import PointerController
    from test_main_loop import Clock, FakeCamera, ScriptedRecognizer, ScriptedTracker
    from test_pointer_controller import FakeMouse

    class DrawingTracker(ScriptedTracker):
        def draw(self, frame, hands):
            HandTracker.draw(frame, hands)                                # the real drawing code

    bad = Hand(tuple([(math.nan, 0.5, 0.0)] * 21), "Right", 0.99)
    mouse = FakeMouse()
    ctl = PointerController(mouse, PythonCursorEngine(clock=lambda: 0.0),
                            (1920, 1080), PointerConfig())

    class Stop:
        n = 0

        def poll(self):
            Stop.n += 1
            return ["stop"] if Stop.n > 3 else []

    main.run_loop(
        FakeCamera([True] * 3), DrawingTracker([[bad], [make_hand()], [bad]]),
        ScriptedRecognizer([MOVE] * 3), ctl, Stop(), show=lambda f: False,
        clock=Clock(), sleep=lambda s: None,
    )
    assert [e for e in mouse.events if e[0] in ("click", "right_click")] == []


def test_the_run_loop_never_passes_a_malformed_hand_to_the_drawing_code():
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    import main
    from cursor_filter import PythonCursorEngine
    from pointer_controller import PointerController
    from test_main_loop import Clock, FakeCamera, ScriptedRecognizer, ScriptedTracker
    from test_pointer_controller import FakeMouse

    seen = []

    class StrictTracker(ScriptedTracker):
        def draw(self, frame, hands):
            seen.extend(hands)                       # a drawer with no defences of its own

    bad = Hand(tuple([(math.nan, 0.5, 0.0)] * 21), "Right", 0.99)
    short = Hand(tuple([(0.5, 0.5, 0.0)] * 3), "Right", 0.99)
    good = make_hand()
    ctl = PointerController(FakeMouse(), PythonCursorEngine(clock=lambda: 0.0),
                            (1920, 1080), PointerConfig())

    class Stop:
        n = 0

        def poll(self):
            Stop.n += 1
            return ["stop"] if Stop.n > 1 else []

    main.run_loop(
        FakeCamera([True]), StrictTracker([[bad, short, good]]),
        ScriptedRecognizer([MOVE]), ctl, Stop(), show=lambda f: False,
        clock=Clock(), sleep=lambda s: None,
    )
    assert seen == [good]
