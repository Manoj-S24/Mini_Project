"""Pointer state machine: cursor move, click, drag and scroll.

Platform independent (no OS or camera calls): it receives a tracked hand and a
gesture result each frame and drives a `mouse` object, so it can be tested
with a fake mouse and recorded landmarks (project plan, section 27).

The click / drag / scroll behaviour is the one from the original main.py:
  * pinch = thumb-index distance / knuckle width (distance independent),
    with hysteresis (start below pinch_threshold, end above release_threshold);
  * the cursor freezes at where you aimed about 200 ms ago while pinching
    (a time window, so the lookback is identical at 15 and 60 fps);
  * a short pinch is one click, a pinch held for hold_threshold seconds drags;
  * a thumb-middle pinch is one right click, released with its own hysteresis.
    Like a mouse, the cursor does not move while it is pressed: it parks where
    you aimed about 200 ms before the pinch, the click is sent there when the
    pinch opens, and the cursor then stays put for right_click_settle seconds
    (the opening fingers disturb the tracked fingertip too);
  * a closed fist is never a pinch, unless the fingertips are so close that it
    is really a pinch wearing a fist's silhouette (fist_override_ratio);
  * two-finger "scroll mode" scrolls joystick-style and never leaves a button held.

Added safety behaviour (plan sections 11, 12 and 25):
  * lost_grace: a hand missing for a moment keeps the cursor/drag where it was
    instead of dropping the drag; only a longer loss releases the button;
  * after a real tracking loss, or when resuming from pause, no pinch can start
    until the hand has opened once (no ghost click when the hand reappears
    already pinching);
  * pause(): releases everything and ignores the hand until resumed;
  * one owner per frame: the pinch that was active when the frame started keeps
    the hand for the whole frame, so the other pinch cannot acquire on the very
    frame the owner releases (it must open once and close again first);
  * a refused button release is never forgotten (release_pending, and the
    adapter's own buttons_held()): no button is pressed again, by either
    pinch, until it has been released;
  * watchdog_check(): another thread can call it to release a held button when
    the main loop has stopped servicing the controller (a stalled frame).

`mouse` interface: move(x, y), down(), up(), click(), scroll(units),
hscroll(direction, ticks), position() -> (x, y).
`engine` interface: smooth_map(x, y, alpha, screen_w, screen_h) -> (px, py),
reset().
"""

from __future__ import annotations

import functools
import math
import threading
import time
from collections import deque
from dataclasses import dataclass


# Wheel data is a 32-bit value and one notch is 120 units: 100 notches per tick
# is far beyond any useful setting and keeps the arithmetic in range.
MAX_WHEEL_UNITS = 12000
MAX_SCROLL_TICKS_PER_SEC = 1000.0


def _serialized(method):
    """Run a controller entry point under the controller's lock, so the
    watchdog thread can never interleave with the main loop's mouse calls."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


def _serving(method):
    """Like _serialized, and note when the controller last did its job: the
    watchdog measures a stalled loop from that moment."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            try:
                return method(self, *args, **kwargs)
            finally:
                self._last_service = self._clock()

    return wrapper


@dataclass(frozen=True)
class PointerConfig:
    hold_threshold: float = 0.25        # s a pinch must be held to start a drag
    pinch_threshold: float = 0.33       # start pinch (ratio of knuckle width)
    release_threshold: float = 0.47     # end pinch (hysteresis)
    # Opt-in: a thumb-index distance tighter than this clicks even if the other
    # fingers curl like a fist. 0 (default) keeps "a closed fist never clicks".
    fist_override_ratio: float = 0.0
    right_pinch_threshold: float = 0.28  # start thumb-middle pinch
    right_release_threshold: float = 0.40  # end it (hysteresis, one click)
    # A thumb-middle contact held longer than this is not a click: the cursor
    # is released again and the pinch fires nothing when it opens. It bounds
    # how long the cursor can stay parked if the fingers just rest together.
    right_pinch_timeout: float = 1.0
    # Off (default): the fist test decides only whether a right pinch may START.
    # A pinch that started cleanly and then opens is a click even if the hand
    # looks like a fist on that last frame (trace.csv: 5 of 50 real right clicks
    # were thrown away that way). On: the old behaviour, also test on release.
    right_release_fist_guard: bool = False
    # The cursor stays where the right click landed for this long (0 = off),
    # so the fingers opening cannot drag it away as the menu appears.
    right_click_settle: float = 0.20
    # How far back the right click looks for "where you aimed" (0 = use the
    # cursor position at the moment the pinch is accepted). Separate from the
    # left click's window because the right pinch uses the middle finger.
    right_anchor_seconds: float = 0.20
    double_click_window: float = 0.40   # s: pair two short pinches into a double click
    # A second pinch inside the window is snapped onto the first click only when
    # it landed within this many screen pixels of it (so hand tremor still makes
    # a double click); farther away it clicks where it was aimed. 0 = exact only.
    double_click_snap_px: float = 30.0
    # After a click, drag drop, right-click hold, scroll or tracking loss the
    # cursor was not following the fingertip. Instead of jumping to it, the gap
    # is faded out over this many seconds (0 = jump at once, as before).
    release_glide_seconds: float = 0.20
    scroll_speed: int = 200             # wheel units per vertical scroll tick
    hscroll_speed: int = 240            # wheel units per horizontal scroll tick
    scroll_ticks_per_sec: float = 6.0   # ticks/s at scroll_amount 1.0
    # One delayed frame must not turn into a burst of scrolling: the time used
    # to accumulate scroll ticks is capped at this many seconds.
    scroll_max_dt: float = 0.10
    # Consecutive frames a pinch must be seen before it counts (1 = as before).
    pinch_confirm_frames: int = 1
    smoothing_alpha: float = 0.8        # max weight of the newest sample
    active_region: float = 1.0          # centred fraction of frame -> screen
    pinch_anchor_seconds: float = 0.20  # click lands where you aimed this long ago
    # MediaPipe's handedness (left/right) confidence, NOT landmark quality, so
    # it is off by default; landmark validity is checked separately.
    min_hand_score: float = 0.0
    lost_grace: float = 0.20            # s a missing hand keeps its state

    def __post_init__(self):
        if not (
            math.isfinite(self.pinch_threshold)
            and math.isfinite(self.release_threshold)
            and 0.0 < self.pinch_threshold < self.release_threshold
        ):
            raise ValueError("need 0 < pinch_threshold < release_threshold (finite)")
        if not (
            math.isfinite(self.fist_override_ratio)
            and 0.0 <= self.fist_override_ratio < self.pinch_threshold
        ):
            raise ValueError("fist_override_ratio must be in [0, pinch_threshold)")
        if not (
            math.isfinite(self.right_pinch_threshold)
            and math.isfinite(self.right_release_threshold)
            and 0.0 < self.right_pinch_threshold < self.right_release_threshold
        ):
            raise ValueError(
                "need 0 < right_pinch_threshold < right_release_threshold"
            )
        if not (math.isfinite(self.right_pinch_timeout) and self.right_pinch_timeout > 0):
            raise ValueError("right_pinch_timeout must be finite and positive")
        if not (math.isfinite(self.right_click_settle) and self.right_click_settle >= 0):
            raise ValueError("right_click_settle must be finite and >= 0")
        if not (math.isfinite(self.right_anchor_seconds) and self.right_anchor_seconds >= 0):
            raise ValueError("right_anchor_seconds must be finite and >= 0")
        if not (math.isfinite(self.double_click_window) and self.double_click_window >= 0):
            raise ValueError("double_click_window must be finite and >= 0")
        if not (math.isfinite(self.double_click_snap_px) and self.double_click_snap_px >= 0):
            raise ValueError("double_click_snap_px must be finite and >= 0")
        if not (math.isfinite(self.release_glide_seconds) and self.release_glide_seconds >= 0):
            raise ValueError("release_glide_seconds must be finite and >= 0")
        if not (math.isfinite(self.scroll_max_dt) and self.scroll_max_dt > 0):
            raise ValueError("scroll_max_dt must be finite and positive")
        if not (isinstance(self.pinch_confirm_frames, int) and self.pinch_confirm_frames >= 1):
            raise ValueError("pinch_confirm_frames must be an integer >= 1")
        if not (math.isfinite(self.hold_threshold) and self.hold_threshold > 0):
            raise ValueError("hold_threshold must be positive")
        if not 0.0 < self.active_region <= 1.0:
            raise ValueError("active_region must be in (0, 1]")
        if not 0.0 < self.smoothing_alpha <= 1.0:
            raise ValueError("smoothing_alpha must be in (0, 1]")
        if not (math.isfinite(self.pinch_anchor_seconds) and self.pinch_anchor_seconds > 0):
            raise ValueError("pinch_anchor_seconds must be finite and positive")
        if not 0.0 <= self.min_hand_score <= 1.0:
            raise ValueError("min_hand_score must be in [0, 1]")
        if not (math.isfinite(self.lost_grace) and self.lost_grace >= 0):
            raise ValueError("lost_grace must be finite and >= 0")
        if not (
            math.isfinite(self.scroll_ticks_per_sec)
            and 0 < self.scroll_ticks_per_sec <= MAX_SCROLL_TICKS_PER_SEC
        ):
            raise ValueError(
                f"scroll_ticks_per_sec must be finite and in (0, {MAX_SCROLL_TICKS_PER_SEC}]"
            )
        for name in ("scroll_speed", "hscroll_speed"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value == 0
                or abs(value) > MAX_WHEEL_UNITS
            ):
                raise ValueError(
                    f"{name} must be a non-zero whole number of wheel units "
                    f"(|value| <= {MAX_WHEEL_UNITS}; 120 = one notch; negative reverses)"
                )
        if not isinstance(self.right_release_fist_guard, bool):
            raise ValueError("right_release_fist_guard must be True or False")


@dataclass(frozen=True)
class FrameStatus:
    """What happened this frame (for the on-screen overlay)."""

    label: str
    cursor: tuple[int, int] | None = None
    tip: tuple[float, float] | None = None
    scroll_direction: str = "NONE"
    tracking_lost: bool = False   # True once, when the grace period ends


def cfg_glide(cfg) -> bool:
    return cfg.release_glide_seconds > 0


def pinch_ratio(hand, frame_w: int, frame_h: int) -> float:
    """Thumb-tip to index-tip distance divided by knuckle width.

    Measured in pixel-proportional space (not skewed normalized space) and
    scaled by hand size, so it is stable at any distance from the camera.
    """
    lm = hand.landmarks

    def pt(i):
        return (lm[i][0] * frame_w, lm[i][1] * frame_h)

    knuckle_width = math.dist(pt(5), pt(17))
    return math.dist(pt(4), pt(8)) / max(knuckle_width, 1e-6)


def right_pinch_ratio(hand, frame_w: int, frame_h: int) -> float:
    """Thumb-tip to middle-tip distance divided by knuckle width.

    Same normalisation as pinch_ratio, so the right click does not depend on
    hand size or distance from the camera. The index finger is not involved,
    which keeps the two gestures independent.
    """
    lm = hand.landmarks

    def pt(i):
        return (lm[i][0] * frame_w, lm[i][1] * frame_h)

    knuckle_width = math.dist(pt(5), pt(17))
    return math.dist(pt(4), pt(12)) / max(knuckle_width, 1e-6)


class PointerController:
    def __init__(self, mouse, engine, screen_size, config: PointerConfig | None = None,
                 clock=time.perf_counter):
        self.mouse = mouse
        self.engine = engine
        self.screen_w, self.screen_h = screen_size
        if self.screen_w <= 2 or self.screen_h <= 2:
            raise ValueError("Invalid screen dimensions")
        self.cfg = config or PointerConfig()

        self.paused = False
        self._lost_since: float | None = None
        self._lost_confirmed = False
        self._await_neutral = False
        self._right_await_neutral = False
        self.last_pinch_ratio: float | None = None
        self.last_right_ratio: float | None = None
        self.min_pinch_ratio: float | None = None
        self._resume_pending = False   # True: next cursor move starts from the real cursor
        self.release_pending = False   # True: Windows refused a button release, still retrying
        # The loop and the watchdog thread both call in: every entry point
        # takes this lock, so mouse calls never interleave.
        self._lock = threading.RLock()
        self._clock = clock
        self._last_service = clock()   # when update()/no_hand() last finished
        self.watchdog_trips = 0        # times the watchdog had to release input
        self._reset_pointer_state()

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    def _reset_pointer_state(self) -> None:
        self.pinching = False
        self.right_pinching = False
        self.dragging = False
        self._last_click_at = None
        self._last_click_pos = None
        self.pinch_start = 0.0
        self.pinch_anchor = None      # cursor position frozen at pinch start
        self.drag_offset = None       # keeps the cursor from jumping on drag start
        self.right_anchor = None      # cursor position parked for a right pinch
        self.right_pinch_start = 0.0
        self._right_abandoned = False  # held past right_pinch_timeout: no click
        self._cursor_hold_until = 0.0  # cursor stays put until this time
        self._pinch_seen = 0           # consecutive frames the left pinch was seen
        self._right_seen = 0           # same for the right pinch
        self._glide = None             # (dx, dy) gap between cursor and fingertip map
        self._glide_t0 = 0.0
        # (timestamp, screen_x, screen_y) for the last pinch_anchor_seconds.
        self.cursor_history = deque()
        self._scroll_acc = 0.0
        self._last_scroll_dir = "NONE"
        # True when a left pinch / drag already owned the hand when this frame
        # began: it keeps the hand for the whole frame (see _right_pinch).
        self._left_owned_at_start = False

    @_serialized
    def release_all(self) -> None:
        """Never leave the mouse button held; forget any pinch in progress."""
        if self.dragging or self.release_pending:
            self._release_button()
        self._flush_adapter_buttons()   # a click whose release the adapter still owes
        self._reset_pointer_state()
        self._resume_pending = True   # the cursor resumes from where it stands

    def _flush_adapter_buttons(self) -> None:
        """One try to release every button the mouse adapter itself still holds.

        release_all() runs at shutdown, pause and tracking loss, where no further
        frame will retry. Never raises: it is called from a finally block.
        """
        if not self._adapter_holds_a_button():
            return
        release = getattr(self.mouse, "release_buttons", None)
        if release is None:
            return
        try:
            release()
        except Exception:
            pass

    def _release_button(self, attempts: int = 3) -> bool:
        """Release the left button, remembering it if Windows refuses.

        mouse.up() returning False means the release was not inserted; the
        button may still be held, so release_pending stays set and the release
        is retried every frame (see _retry_release) instead of being forgotten.
        Backends whose up() returns None are taken to have succeeded.
        """
        for _ in range(max(1, attempts)):
            if self.mouse.up() is not False:
                self.release_pending = False
                return True
        self.release_pending = True
        return False

    def _retry_release(self) -> None:
        if self.release_pending:
            self._release_button(attempts=1)
        if self._adapter_holds_a_button():
            release = getattr(self.mouse, "release_buttons", None)
            if release is not None:
                release()

    def _adapter_holds_a_button(self) -> bool:
        """True when the mouse adapter itself says a release is unresolved
        (SendInputMouse.buttons_held()). Backends without it never say so."""
        held = getattr(self.mouse, "buttons_held", None)
        if held is None:
            return False
        try:
            return bool(held())
        except Exception:
            return False

    @property
    def input_safe_to_press(self) -> bool:
        """False while any button release is unconfirmed: nothing may press.

        One gate for every action that starts with a press (left click, drag,
        right click), instead of a different check in each handler.
        """
        return not self.release_pending and not self._adapter_holds_a_button()

    def watchdog_check(self, now: float | None = None, stale_after: float = 1.0) -> bool:
        """Called from another thread. Releases input when the loop has stopped.

        If update()/no_hand() has not finished for `stale_after` seconds while a
        drag, a pinch, a right pinch or an unconfirmed release is active, the
        main loop is stuck (a slow frame, a blocked call): the button is
        released and the pinch dropped without a click. The hand must then open
        once before anything can start again. Returns True when it did that.

        It never waits for the loop: if the controller is busy inside update()
        the loop is alive and there is nothing to do.
        """
        if not self._lock.acquire(blocking=False):
            return False
        try:
            now = self._clock() if now is None else now
            if not (now - self._last_service >= stale_after):
                return False
            if self.paused:
                return False

            if self.release_pending or self._adapter_holds_a_button():
                self._retry_release()       # keep trying while the loop is away

            active = self.dragging or self.pinching or self.right_pinching
            if not active:
                return False

            if self.dragging:
                self._release_button()
            self._reset_pointer_state()
            self._resume_pending = True
            self._await_neutral = True
            self._right_await_neutral = True
            self.engine.reset()
            self.watchdog_trips += 1
            return True
        finally:
            self._lock.release()

    def _prune_history(self, now: float) -> None:
        """Drop samples older than the anchor window (bounds memory and makes
        the anchor a fixed lookback in seconds, not in frames)."""
        cutoff = now - max(self.cfg.pinch_anchor_seconds, self.cfg.right_anchor_seconds)
        while self.cursor_history and self.cursor_history[0][0] < cutoff:
            self.cursor_history.popleft()

    def _lookback(self, now: float, seconds: float):
        """Oldest remembered cursor position that is at most `seconds` old,
        or None. Each gesture reads its own window from the shared history."""
        self._prune_history(now)
        cutoff = now - seconds
        for stamp, x, y in self.cursor_history:
            if stamp >= cutoff:
                return (x, y)
        return None

    @_serialized
    def pause(self) -> None:
        self.release_all()
        self.engine.reset()
        self.paused = True

    @_serialized
    def resume(self) -> None:
        self.paused = False
        self._await_neutral = True
        self._right_await_neutral = True

    @_serialized
    def toggle_pause(self) -> bool:
        if self.paused:
            self.resume()
        else:
            self.pause()
        return self.paused

    # ------------------------------------------------------------------
    # Per-frame entry points
    # ------------------------------------------------------------------

    @_serving
    def no_hand(self, now: float) -> FrameStatus:
        """Call every frame the hand is missing (or not trusted)."""
        self._retry_release()
        if self.paused:
            return FrameStatus("PAUSED")

        # Scroll progress and its direction must not survive a gap: the hand
        # may come back somewhere else.
        self._scroll_acc = 0.0
        self._last_scroll_dir = "NONE"

        if self._lost_since is None:
            self._lost_since = now

        if now - self._lost_since < self.cfg.lost_grace:
            return FrameStatus("HOLD")

        newly_lost = not self._lost_confirmed
        if newly_lost:
            self.release_all()
            self.engine.reset()
            self._await_neutral = True
            self._right_await_neutral = True
            self._lost_confirmed = True

        return FrameStatus("NO HAND", tracking_lost=newly_lost)

    @_serving
    def update(self, hand, result, is_fist, frame_w: int, frame_h: int,
               now: float, dt: float) -> FrameStatus:
        """Call every frame a trusted hand is present.

        result  -- GestureResult from GestureRecognizer.process(hand)
        is_fist -- zero-argument callable (evaluated only when needed)
        """
        self._retry_release()
        if self.paused:
            return FrameStatus("PAUSED")

        # The hand is back after a gap (short ones are only "HOLD"): it may
        # have returned somewhere else, so the cursor must not jump to it.
        if self._lost_since is not None:
            self._resume_pending = True

        self._lost_since = None
        self._lost_confirmed = False

        gesture = result.gesture
        scroll_direction = "NONE"

        # One action owns the hand at a time. If a left pinch/drag or right
        # pinch was already active when SCROLL_MODE appears, finish that action
        # first; do not cancel it and start scrolling in the same frame.
        pointing_action_active = self.pinching or self.dragging or self.right_pinching

        if gesture == "SCROLL_MODE" and not pointing_action_active:
            self._leave_pointing()
            # A refused drag release must be confirmed before another action
            # (including scrolling) is allowed to begin.
            if self.input_safe_to_press:
                scroll_direction = self._scroll(result, dt)
            else:
                self._scroll_acc = 0.0
                self._last_scroll_dir = "NONE"
        else:
            # While a click/drag owns the hand, suppress scrolling and keep
            # servicing its pinch detector until it finishes. Conversely,
            # _leave_pointing() puts both pinch detectors behind their neutral
            # gates while scroll mode is active, so a held pinch cannot fire
            # when scrolling ends.
            self._scroll_acc = 0.0
            self._last_scroll_dir = "NONE"
            # Who owned the hand when this frame began keeps it all frame long:
            # _pinch() may release the left pinch, and _right_pinch() must not
            # read that as "nobody owns it" and acquire on the same sample.
            self._left_owned_at_start = self.pinching or self.dragging
            self._pinch(hand, is_fist, frame_w, frame_h, now)
            self._right_pinch(hand, is_fist, frame_w, frame_h, now)

        if self.dragging:
            label = "DRAGGING"
        elif self.pinching:
            label = "PINCHING"
        else:
            label = gesture

        cursor, tip = self._move(hand, gesture, now)

        return FrameStatus(label, cursor, tip, scroll_direction)

    # ------------------------------------------------------------------
    # Scroll
    # ------------------------------------------------------------------

    def _leave_pointing(self) -> None:
        """Entering scroll mode: never leave the mouse button held."""
        if self.dragging:
            self._release_button()          # retried and remembered if refused
        self.dragging = False
        self.pinching = False
        self.right_pinching = False
        self.right_anchor = None
        self._right_abandoned = False
        self._cursor_hold_until = 0.0
        self._pinch_seen = 0
        self._right_seen = 0
        self._resume_pending = True
        # Pinch handlers do not run in scroll mode, so a pinch that stays closed
        # across it would start from nothing when pointing resumes. Both pinches
        # must be seen open before they can count again.
        self._await_neutral = True
        self._right_await_neutral = True
        self._last_click_at = None          # scrolling ends a double-click pair
        self._last_click_pos = None
        self.pinch_anchor = None
        self.drag_offset = None
        self.cursor_history.clear()

    def _scroll(self, result, dt: float) -> str:
        direction = result.scroll_direction

        if direction == "NONE":
            self._scroll_acc = 0.0
        else:
            if direction != self._last_scroll_dir:
                self._scroll_acc = 0.0

            # Joystick-style: further from centre = faster, independent of FPS.
            dt = min(dt, self.cfg.scroll_max_dt)
            self._scroll_acc += self.cfg.scroll_ticks_per_sec * result.scroll_amount * dt
            ticks = int(self._scroll_acc)

            if ticks > 0:
                self._scroll_acc -= ticks

                if direction == "UP":
                    self.mouse.scroll(self.cfg.scroll_speed * ticks)
                elif direction == "DOWN":
                    self.mouse.scroll(-self.cfg.scroll_speed * ticks)
                elif direction in ("LEFT", "RIGHT"):
                    self.mouse.hscroll(
                        direction, ticks, units_per_tick=self.cfg.hscroll_speed
                    )

        self._last_scroll_dir = direction
        return direction

    # ------------------------------------------------------------------
    # Pinch: click and drag
    # ------------------------------------------------------------------

    def _pinch(self, hand, is_fist, frame_w: int, frame_h: int, now: float) -> None:
        cfg = self.cfg
        distance = pinch_ratio(hand, frame_w, frame_h)
        self.last_pinch_ratio = distance
        if self.min_pinch_ratio is None or distance < self.min_pinch_ratio:
            self.min_pinch_ratio = distance

        # After a tracking loss the hand must open once before a pinch counts.
        if self._await_neutral and distance > cfg.release_threshold:
            self._await_neutral = False

        can_start = (
            not self.pinching
            and not self._await_neutral
            # Never press again while the last release is unconfirmed.
            and self.input_safe_to_press
            # One owner at a time: a right pinch in progress keeps the hand.
            and not self.right_pinching
            and distance < cfg.pinch_threshold
            # A very tight thumb-index contact is a pinch even when the other
            # fingers are curled enough for the fist classifier: a fist's
            # fingertips are not this close to each other.
            and (distance < cfg.fist_override_ratio or not is_fist())
        )
        self._pinch_seen = self._pinch_seen + 1 if can_start else 0

        # A left pinch that lost to a right pinch in progress must open before
        # it can start, or it would take over the moment the right one ends.
        if (
            self.right_pinching
            and not self.pinching
            and not self._await_neutral
            and distance < cfg.pinch_threshold
        ):
            self._await_neutral = True

        if can_start and self._pinch_seen >= cfg.pinch_confirm_frames:
            self._pinch_seen = 0
            self.pinching = True
            self.dragging = False
            self.drag_offset = None
            self.pinch_start = now

            # Freeze the cursor where you were aiming about 200 ms ago,
            # before the fingers started closing.
            anchor = self._lookback(now, cfg.pinch_anchor_seconds)
            if anchor is not None:
                self.pinch_anchor = anchor
                self.mouse.move(*self.pinch_anchor)
            else:
                self.pinch_anchor = tuple(self.mouse.position())

        elif self.pinching and distance > cfg.release_threshold:
            if self.dragging:
                self._release_button()   # a held pinch was a drag
                self._resume_pending = True
            else:
                self._click(now)     # a short pinch is one click (or a double)

            self.dragging = False
            self.pinching = False
            self.pinch_anchor = None
            self.drag_offset = None

        # Hold-to-drag.
        if self.pinching and not self.dragging:
            if now - self.pinch_start >= cfg.hold_threshold:
                if not self.input_safe_to_press or self.mouse.down() is False:
                    # Windows refused the press (or a release is unconfirmed):
                    # this is not a drag and no button is held. The fingers
                    # must open before a new pinch.
                    self.pinching = False
                    self.pinch_anchor = None
                    self._await_neutral = True
                    return
                self.dragging = True
                self.drag_offset = None
                # A drag is not a click: it must not pair with the next pinch.
                self._last_click_at = None
                self._last_click_pos = None

    def _click(self, now: float) -> None:
        """Deliver a short-pinch click, pairing two quick pinches into a double.

        The first click is never delayed: a single click must stay immediate.
        A second click inside double_click_window that lands within
        double_click_snap_px of the first is moved onto the first click's
        position, so Windows sees two clicks at the same point and reports one
        double click despite hand tremor. A second click aimed anywhere else is
        a new click where the user aimed; it is never redirected.
        """
        cfg = self.cfg
        pos = (
            tuple(self.pinch_anchor)
            if self.pinch_anchor is not None
            else tuple(self.mouse.position())
        )
        if (
            cfg.double_click_window > 0
            and self._last_click_at is not None
            and now - self._last_click_at <= cfg.double_click_window
            and self._last_click_pos is not None
            and math.dist(pos, self._last_click_pos) <= cfg.double_click_snap_px
        ):
            first = self._last_click_pos
            self._last_click_at = None
            self._last_click_pos = None
            if tuple(self.mouse.position()) != tuple(first):
                self.mouse.move(*first)
            self.mouse.click()
            return

        self.mouse.click()
        self._last_click_at = now
        self._last_click_pos = pos

    # ------------------------------------------------------------------
    # Right click: thumb-middle pinch
    # ------------------------------------------------------------------

    def _park_cursor(self, now: float):
        """Park the cursor where you were aiming ~pinch_anchor_seconds ago.

        Pressing the fingers together moves the tracked fingertip, so "where
        the cursor is now" is already off target. The oldest sample inside the
        right_anchor_seconds window is the position from before the fingers
        started to close; the cursor is moved back there and held (with a
        window of 0 it is held where it already is). Returns that position.
        """
        if self.cfg.right_anchor_seconds > 0:
            anchor = self._lookback(now, self.cfg.right_anchor_seconds)
            if anchor is not None:
                self.mouse.move(*anchor)
                return anchor
        return tuple(self.mouse.position())

    def _cursor_held(self, now: float) -> bool:
        """True while the cursor must not follow the fingertip because of a
        right click: parked during the pinch, or settling right after it."""
        return (
            (self.right_pinching and self.right_anchor is not None)
            or now < self._cursor_hold_until
        )

    def _right_pinch(self, hand, is_fist, frame_w: int, frame_h: int, now: float) -> None:
        """One right click when the thumb-middle pinch opens.

        It is a separate gesture, so it is ignored while the left button is
        busy (left pinch, drag), while scrolling, or while the hand is a fist:
        firing a right click in those states would cancel the action the user
        is already performing. Hysteresis: start below 0.28, release above
        0.40, so a finger hovering around the threshold cannot chatter.

        Windows opens the context menu when the right button is released, at
        the cursor position of that moment, so the position is what matters:
        the cursor is parked when the pinch starts and the click is sent there.
        """
        cfg = self.cfg
        distance = right_pinch_ratio(hand, frame_w, frame_h)
        self.last_right_ratio = distance

        # After a tracking loss the fingers must open once, exactly like the
        # left pinch, otherwise a hand that reappears pinched fires a click.
        if self._right_await_neutral and distance > cfg.right_release_threshold:
            self._right_await_neutral = False

        # The left owner as the frame began counts too: _pinch() has already
        # run this frame and may just have released it (see update()).
        owner_busy = self.pinching or self.dragging or self._left_owned_at_start
        busy = owner_busy or self._await_neutral

        # A right pinch that lost to the left one (or to a drag) must open
        # before it can start, or it would fire the moment the left one ends.
        if (
            not self.right_pinching
            and not self._right_await_neutral
            and owner_busy
            and distance < cfg.right_pinch_threshold
        ):
            self._right_await_neutral = True

        if not self.right_pinching:
            can_start = (
                not busy
                and not self._right_await_neutral
                # A left pinch being confirmed keeps priority on a tie.
                and self._pinch_seen == 0
                and self.input_safe_to_press
                and distance < cfg.right_pinch_threshold
                and not is_fist()
            )
            self._right_seen = self._right_seen + 1 if can_start else 0
            if can_start and self._right_seen >= cfg.pinch_confirm_frames:
                self._right_seen = 0
                self.right_pinching = True
                self._right_abandoned = False
                self.right_pinch_start = now
                self.right_anchor = self._park_cursor(now)
        elif distance > cfg.right_release_threshold:
            self.right_pinching = False
            self.right_anchor = None
            abandoned, self._right_abandoned = self._right_abandoned, False
            if (
                not owner_busy
                and not abandoned
                and self.input_safe_to_press
                and not (cfg.right_release_fist_guard and is_fist())
            ):
                self.mouse.right_click()          # the cursor is still parked here
                self._cursor_hold_until = now + cfg.right_click_settle
                # A right click between two left clicks ends the pending pair.
                self._last_click_at = None
                self._last_click_pos = None
        elif (
            not self._right_abandoned
            and now - self.right_pinch_start > cfg.right_pinch_timeout
        ):
            # Fingers resting together, not a click: give the cursor back.
            self._right_abandoned = True
            self.right_anchor = None

    # ------------------------------------------------------------------
    # Cursor movement
    # ------------------------------------------------------------------

    def _active(self, value: float) -> float:
        """Stretch the central active_region of the frame to the full 0..1."""
        region = self.cfg.active_region
        if region >= 1.0:
            return value
        low = (1.0 - region) / 2.0
        return min(max((value - low) / region, 0.0), 1.0)

    def _move(self, hand, gesture: str, now: float):
        # Move only in MOVE mode, or while pinching / dragging. While pinching
        # (before the drag starts) the cursor stays frozen so the click lands
        # where you aimed.
        if not (gesture == "MOVE" or self.pinching or self.dragging):
            self.engine.reset()
            self._resume_pending = True
            return None, None

        raw_x, raw_y = hand.index_tip_normalized()
        tip = (self._active(raw_x), self._active(raw_y))

        if self.pinching and not self.dragging:
            self._resume_pending = True
            return None, tip

        # A right pinch parks the cursor, and it stays put briefly after the
        # click, so the click lands where you aimed.
        if not self.dragging and self._cursor_held(now):
            self._resume_pending = True
            return None, tip

        target_x, target_y = self.engine.smooth_map(
            tip[0], tip[1], self.cfg.smoothing_alpha, self.screen_w, self.screen_h
        )

        if self.dragging and self.pinch_anchor is not None:
            # First drag frame: remember the gap between the frozen cursor and
            # the finger so the cursor continues from where it is, not jumps.
            if self.drag_offset is None:
                self.drag_offset = (
                    self.pinch_anchor[0] - target_x,
                    self.pinch_anchor[1] - target_y,
                )
            target_x += self.drag_offset[0]
            target_y += self.drag_offset[1]

        # Resuming after the cursor stood still: start from where it really is
        # and fade the gap to the fingertip out, instead of jumping to it.
        if self._resume_pending:
            self._resume_pending = False
            if cfg_glide(self.cfg) and not self.dragging:
                here = self.mouse.position()
                self._glide = (here[0] - target_x, here[1] - target_y)
                self._glide_t0 = now
        if self._glide is not None:
            span = self.cfg.release_glide_seconds
            fade = 1.0 - (now - self._glide_t0) / span if span > 0 else 0.0
            if fade <= 0.0 or self.dragging:
                self._glide = None
            else:
                target_x = int(round(target_x + self._glide[0] * fade))
                target_y = int(round(target_y + self._glide[1] * fade))

        # Keep the cursor away from the extreme screen corners.
        safe_x = max(1, min(target_x, self.screen_w - 2))
        safe_y = max(1, min(target_y, self.screen_h - 2))

        self.mouse.move(safe_x, safe_y)

        if not self.dragging:
            self.cursor_history.append((now, safe_x, safe_y))
            self._prune_history(now)

        return (safe_x, safe_y), tip
