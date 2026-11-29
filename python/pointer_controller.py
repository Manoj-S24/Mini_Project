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
  * a thumb-middle pinch is one right click, released with its own hysteresis;
  * a closed fist is never a pinch, unless the fingertips are so close that it
    is really a pinch wearing a fist's silhouette (fist_override_ratio);
  * two-finger "scroll mode" scrolls joystick-style and never leaves a button held.

Added safety behaviour (plan sections 11, 12 and 25):
  * lost_grace: a hand missing for a moment keeps the cursor/drag where it was
    instead of dropping the drag; only a longer loss releases the button;
  * after a real tracking loss, or when resuming from pause, no pinch can start
    until the hand has opened once (no ghost click when the hand reappears
    already pinching);
  * pause(): releases everything and ignores the hand until resumed.

`mouse` interface: move(x, y), down(), up(), click(), scroll(units),
hscroll(direction, ticks), position() -> (x, y).
`engine` interface: smooth_map(x, y, alpha, screen_w, screen_h) -> (px, py),
reset().
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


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
    double_click_window: float = 0.40   # s: pair two short pinches into a double click
    scroll_speed: int = 200             # wheel units per scroll tick
    scroll_ticks_per_sec: float = 6.0   # ticks/s at scroll_amount 1.0
    smoothing_alpha: float = 0.8        # max weight of the newest sample
    active_region: float = 1.0          # centred fraction of frame -> screen
    pinch_anchor_seconds: float = 0.20  # click lands where you aimed this long ago
    min_hand_score: float = 0.6         # below this the hand is ignored
    lost_grace: float = 0.20            # s a missing hand keeps its state

    def __post_init__(self):
        if not 0.0 < self.pinch_threshold < self.release_threshold:
            raise ValueError("need 0 < pinch_threshold < release_threshold")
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
        if not (math.isfinite(self.double_click_window) and self.double_click_window >= 0):
            raise ValueError("double_click_window must be finite and >= 0")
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
        if self.lost_grace < 0:
            raise ValueError("lost_grace cannot be negative")
        if self.scroll_ticks_per_sec <= 0 or self.scroll_speed == 0:
            raise ValueError("scroll settings must be non-zero")


@dataclass(frozen=True)
class FrameStatus:
    """What happened this frame (for the on-screen overlay)."""

    label: str
    cursor: tuple[int, int] | None = None
    tip: tuple[float, float] | None = None
    scroll_direction: str = "NONE"
    tracking_lost: bool = False   # True once, when the grace period ends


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
    def __init__(self, mouse, engine, screen_size, config: PointerConfig | None = None):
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
        # (timestamp, screen_x, screen_y) for the last pinch_anchor_seconds.
        self.cursor_history = deque()
        self._scroll_acc = 0.0
        self._last_scroll_dir = "NONE"

    def release_all(self) -> None:
        """Never leave the mouse button held; forget any pinch in progress."""
        if self.dragging:
            self.mouse.up()
        self._reset_pointer_state()

    def _prune_history(self, now: float) -> None:
        """Drop samples older than the anchor window (bounds memory and makes
        the anchor a fixed lookback in seconds, not in frames)."""
        cutoff = now - self.cfg.pinch_anchor_seconds
        while self.cursor_history and self.cursor_history[0][0] < cutoff:
            self.cursor_history.popleft()

    def pause(self) -> None:
        self.release_all()
        self.engine.reset()
        self.paused = True

    def resume(self) -> None:
        self.paused = False
        self._await_neutral = True
        self._right_await_neutral = True

    def toggle_pause(self) -> bool:
        if self.paused:
            self.resume()
        else:
            self.pause()
        return self.paused

    # ------------------------------------------------------------------
    # Per-frame entry points
    # ------------------------------------------------------------------

    def no_hand(self, now: float) -> FrameStatus:
        """Call every frame the hand is missing (or not trusted)."""
        if self.paused:
            return FrameStatus("PAUSED")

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

    def update(self, hand, result, is_fist, frame_w: int, frame_h: int,
               now: float, dt: float) -> FrameStatus:
        """Call every frame a trusted hand is present.

        result  -- GestureResult from GestureRecognizer.process(hand)
        is_fist -- zero-argument callable (evaluated only when needed)
        """
        if self.paused:
            return FrameStatus("PAUSED")

        self._lost_since = None
        self._lost_confirmed = False

        gesture = result.gesture
        scroll_direction = "NONE"

        if gesture == "SCROLL_MODE":
            self._leave_pointing()
            scroll_direction = self._scroll(result, dt)
        else:
            self._scroll_acc = 0.0
            self._last_scroll_dir = "NONE"
            self._pinch(hand, is_fist, frame_w, frame_h, now)
            self._right_pinch(hand, is_fist, frame_w, frame_h)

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
            self.mouse.up()
        self.dragging = False
        self.pinching = False
        self.right_pinching = False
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
            self._scroll_acc += self.cfg.scroll_ticks_per_sec * result.scroll_amount * dt
            ticks = int(self._scroll_acc)

            if ticks > 0:
                self._scroll_acc -= ticks

                if direction == "UP":
                    self.mouse.scroll(self.cfg.scroll_speed * ticks)
                elif direction == "DOWN":
                    self.mouse.scroll(-self.cfg.scroll_speed * ticks)
                elif direction in ("LEFT", "RIGHT"):
                    self.mouse.hscroll(direction, ticks)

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

        if (
            not self.pinching
            and not self._await_neutral
            and distance < cfg.pinch_threshold
            # A very tight thumb-index contact is a pinch even when the other
            # fingers are curled enough for the fist classifier: a fist's
            # fingertips are not this close to each other.
            and (distance < cfg.fist_override_ratio or not is_fist())
        ):
            self.pinching = True
            self.dragging = False
            self.drag_offset = None
            self.pinch_start = now

            # Freeze the cursor where you were aiming about 200 ms ago,
            # before the fingers started closing.
            self._prune_history(now)
            if self.cursor_history:
                self.pinch_anchor = self.cursor_history[0][1:]
                self.mouse.move(*self.pinch_anchor)
            else:
                self.pinch_anchor = tuple(self.mouse.position())

        elif self.pinching and distance > cfg.release_threshold:
            if self.dragging:
                self.mouse.up()      # a held pinch was a drag
            else:
                self._click(now)     # a short pinch is one click (or a double)

            self.dragging = False
            self.pinching = False
            self.pinch_anchor = None
            self.drag_offset = None

        # Hold-to-drag.
        if self.pinching and not self.dragging:
            if now - self.pinch_start >= cfg.hold_threshold:
                self.mouse.down()
                self.dragging = True
                self.drag_offset = None
                # A drag is not a click: it must not pair with the next pinch.
                self._last_click_at = None
                self._last_click_pos = None

    def _click(self, now: float) -> None:
        """Deliver a short-pinch click, pairing two quick pinches into a double.

        The first click is never delayed: a single click must stay immediate.
        The second click inside double_click_window is moved back to the first
        click's locked position, so Windows sees two clicks at the same point
        and reports one double click instead of two clicks at two places.
        """
        cfg = self.cfg
        if (
            cfg.double_click_window > 0
            and self._last_click_at is not None
            and now - self._last_click_at <= cfg.double_click_window
        ):
            pos = self._last_click_pos
            self._last_click_at = None
            self._last_click_pos = None
            if tuple(self.mouse.position()) != tuple(pos):
                self.mouse.move(*pos)
            self.mouse.click()
            return

        pos = (
            tuple(self.pinch_anchor)
            if self.pinch_anchor is not None
            else tuple(self.mouse.position())
        )
        self.mouse.click()
        self._last_click_at = now
        self._last_click_pos = pos

    # ------------------------------------------------------------------
    # Right click: thumb-middle pinch
    # ------------------------------------------------------------------

    def _right_pinch(self, hand, is_fist, frame_w: int, frame_h: int) -> None:
        """One right click when the thumb-middle pinch opens.

        It is a separate gesture, so it is ignored while the left button is
        busy (left pinch, drag), while scrolling, or while the hand is a fist:
        firing a right click in those states would cancel the action the user
        is already performing. Hysteresis: start below 0.28, release above
        0.40, so a finger hovering around the threshold cannot chatter.
        """
        cfg = self.cfg
        distance = right_pinch_ratio(hand, frame_w, frame_h)
        self.last_right_ratio = distance

        # After a tracking loss the fingers must open once, exactly like the
        # left pinch, otherwise a hand that reappears pinched fires a click.
        if self._right_await_neutral and distance > cfg.right_release_threshold:
            self._right_await_neutral = False

        busy = self.pinching or self.dragging or self._await_neutral

        if not self.right_pinching:
            if (
                not busy
                and not self._right_await_neutral
                and distance < cfg.right_pinch_threshold
                and not is_fist()
            ):
                self.right_pinching = True
        elif distance > cfg.right_release_threshold:
            self.right_pinching = False
            if not busy and not is_fist():
                self.mouse.right_click()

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
            return None, None

        raw_x, raw_y = hand.index_tip_normalized()
        tip = (self._active(raw_x), self._active(raw_y))

        if self.pinching and not self.dragging:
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

        # Keep the cursor away from the extreme screen corners.
        safe_x = max(1, min(target_x, self.screen_w - 2))
        safe_y = max(1, min(target_y, self.screen_h - 2))

        self.mouse.move(safe_x, safe_y)

        if not self.dragging:
            self.cursor_history.append((now, safe_x, safe_y))
            self._prune_history(now)

        return (safe_x, safe_y), tip
