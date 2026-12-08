"""Universal Gesture Pointer - Windows entry point.

    python python/main.py [--camera N]

Camera -> hand landmarks -> gesture -> pointer state machine -> Windows mouse.

Stop: Q in the camera window, Ctrl+Alt+Q anywhere, or Ctrl+C in the terminal.
Pause / resume (to type on the keyboard): Ctrl+Alt+P.
Diagnostics overlay: D in the camera window.

Importing this module has no side effects; everything starts in main().
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import time
import traceback

import cv2

from camera import Camera
from cursor_filter import load_engine
from diagnostics import DiagnosticsState, draw_overlay
from gesture_recognizer import GestureRecognizer
from hand_tracker import HandTracker, hand_is_plausible, select_hand
from hand_routing import select_handed_hand
from shortcut_controller import ShortcutController
from shortcut_recognizer import ShortcutRecognizer
from shortcut_trace import ShortcutTrace
from pointer_controller import PointerConfig, PointerController
from trace_log import FrameTrace, TracingMouse
from watchdog import Watchdog
from win_input import Hotkeys, create_mouse, foreground_is_elevated

WINDOW_TITLE = "Universal Gesture Pointer"
ELEVATED_TARGET_WARNING = "Target window is elevated: run as Administrator"
INPUT_REJECTED_WARNING = "Windows rejected mouse input (elevated window or locked desktop?)"
BUTTON_STUCK_WARNING = "Mouse button release was rejected: retrying"
WATCHDOG_WARNING = "Watchdog released the mouse: a frame stalled"
INPUT_REJECTED_SHOWN_FOR = 3.0   # seconds the overlay keeps that warning

# The watchdog releases input when no frame was processed for this long while a
# button or pinch is active. Normal frames take ~33 ms, so anything under 0.2 s
# could fire during ordinary work; a minute is already "the loop is dead".
WATCHDOG_MIN_SECONDS = 0.2
WATCHDOG_MAX_SECONDS = 60.0
WATCHDOG_DEFAULT_SECONDS = 1.0

# One Euro filter tuning (see cursor_filter.py). Measured on the project's C
# engine at 30 fps: beta 8 -> 44 ms lag when pointing slowly; beta 15 -> 28 ms
# for about 0.1 px more jitter on a 1920 px screen. Set FILTER_BETA = 8.0 to
# get back the previous feel.
FILTER_MIN_CUTOFF = 1.2
FILTER_BETA = 15.0
FILTER_D_CUTOFF = 1.0

# Separate confidence gate for shortcut execution only. The existing right-
# hand pointer continues to use PointerConfig.min_hand_score unchanged.
SHORTCUT_MIN_HAND_SCORE = 0.60
SHORTCUT_NOTE_SHOWN_FOR = 4.0     # seconds an execution result or failure stays visible
SHORTCUT_FAILURE_SHOWN_FOR = SHORTCUT_NOTE_SHOWN_FOR  # compatibility alias

# MediaPipe's handedness convention depends on whether the image is mirrored.
# Although camera.py flips frames, the observed camera output on this machine
# labels the physical hands in reverse. Default to `swap` so the physical RIGHT
# hand drives the pointer and the physical LEFT hand drives shortcuts. Use
# --hand-labels as-is to restore the unswapped MediaPipe convention if needed.
HAND_LABEL_MODES = {"swap": False, "as-is": True}
DEFAULT_HAND_LABELS = "swap"


def draw_text(frame, text, origin, scale, color):
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def usable_hand(hands, min_score):
    """Most confident hand, or None if its landmarks cannot be trusted.

    Landmark validity is always checked. min_score is an optional extra gate on
    MediaPipe's handedness (left/right) confidence; 0 turns it off, because an
    unsure left/right label says nothing about how good the landmarks are.
    """
    hand = select_hand(hands)
    if hand is None or not hand_is_plausible(hand):
        return None
    if min_score > 0 and hand.score < min_score:
        return None
    return hand


def check_watchdog_seconds(value):
    """Validate --watchdog-seconds; None (watchdog off) passes through."""
    if value is None:
        return None
    if not (
        isinstance(value, (int, float))
        and math.isfinite(value)
        and WATCHDOG_MIN_SECONDS <= value <= WATCHDOG_MAX_SECONDS
    ):
        raise ValueError(
            f"--watchdog-seconds must be between {WATCHDOG_MIN_SECONDS:g} and "
            f"{WATCHDOG_MAX_SECONDS:g} (use --no-watchdog to turn it off)"
        )
    return float(value)


def make_watchdog(controller, seconds):
    """A Watchdog for the controller, or None when seconds is None (off)."""
    if seconds is None:
        return None
    return Watchdog(controller, stale_after=seconds)


def backend_notice(mouse):
    """A one-line warning when the backend cannot tell whether input was
    accepted (PyAutoGUI), otherwise None. Backends that do not say get none."""
    if getattr(mouse, "acknowledges_input", None) is False:
        return (
            "Note: the pyautogui backend is best-effort: it cannot report a refused "
            "click or button release (the trace marks its results 'unknown'). "
            "Use --backend sendinput for acknowledged input."
        )
    return None


def shortcut_result_text(command, result) -> str:
    """Describe only what the shortcut controller can actually verify."""
    outcome = getattr(result, "outcome", "UNCONFIRMED")
    message = str(getattr(result, "message", "") or "")
    if outcome == "NO_TARGET":
        label, detail = "NO TARGET", message or command.replace("_", " ")
    elif outcome == "APPLIED":
        label, detail = "APPLIED", message or command.replace("_", " ")
    elif outcome == "SENT":
        label = "SENT"
        detail = f"{command.replace('_', ' ')} (target handling not verified)"
    elif outcome == "UNCONFIRMED":
        label, detail = "UNCONFIRMED", message or "Controller returned no verifiable result"
    else:
        label, detail = f"RESULT {outcome}", message or command.replace("_", " ")
    return f"{label}: {detail}"[:70]


def rebase_scroll(recognizer) -> None:
    """A frame without a hand: the hand may return elsewhere, so the scroll
    centre is forgotten (recognizers without the method are left alone)."""
    rebase = getattr(recognizer, "rebase_scroll", None)
    if rebase is not None:
        rebase()


def cv2_show(frame):
    """Show a frame (None keeps the window responsive).

    Returns True to quit, "overlay" to toggle the diagnostics panel, else False.
    """
    if frame is not None:
        cv2.imshow(WINDOW_TITLE, frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        return True
    if key == ord("d"):
        return "overlay"
    return False


def apply_ui_action(action, state: DiagnosticsState) -> bool:
    """Handle what show() returned; True means the loop must quit."""
    if action == "overlay":
        state.visible = not state.visible
        return False
    return bool(action)


def open_camera(index=None):
    """Start the requested camera, or block until one is found."""
    if index is not None:
        camera = Camera(camera_index=index)
        camera.start()
        return camera

    while True:
        available = Camera.discover_cameras()

        if available:
            print("Available cameras:", available)
            camera = Camera(camera_index=available[0])
            camera.start()
            return camera

        print("No camera detected. Retrying in 5 seconds...")
        time.sleep(5)


def run_loop(camera, tracker, recognizer, controller, hotkeys, show,
             clock=time.perf_counter, sleep=time.sleep, max_frames=None,
             diagnostics=None, elevation_check=None, trace=None,
             shortcut_recognizer=None, shortcut_controller=None,
             hand_label_mode="", shortcut_trace=None) -> None:
    """The real-time loop. All collaborators are injected so it can be tested.

    trace -- optional FrameTrace; gets one row per processed frame.
    hand_label_mode -- shown on screen so a calibration photo names the convention.
    shortcut_trace -- optional ShortcutTrace; one row per frame for the left hand.
    """
    frame_size = (0, 0)
    shortcut_frame_size = (0, 0)
    fps = 0.0
    previous = clock()
    iterations = 0
    diag = diagnostics if diagnostics is not None else DiagnosticsState()
    diag.engine = getattr(getattr(controller, "engine", None), "name", "python")
    elevation_checked_at = None
    rejected_seen = 0
    rejected_until = 0.0
    watchdog_seen = 0
    watchdog_until = 0.0
    shortcut_note = None
    shortcut_note_until = 0.0
    shortcut_recovery_required = False
    shortcut_reset_before_process = False

    def report_shortcut_failure(error, timestamp):
        """Keep a left-hand failure from terminating the right-hand mouse loop."""
        nonlocal shortcut_note, shortcut_note_until, shortcut_recovery_required
        nonlocal shortcut_reset_before_process
        shortcut_note = f"SHORTCUT FAILED: {error}"[:70]
        shortcut_note_until = timestamp + SHORTCUT_NOTE_SHOWN_FOR
        shortcut_recovery_required = True
        reset_succeeded = False
        try:
            # A reset is essential after a detector/recognizer fault: the next
            # action must be preceded by a fresh neutral pose.
            shortcut_recognizer.reset()
            shortcut_recovery_required = False
            shortcut_reset_before_process = True
            reset_succeeded = True
        except Exception as reset_error:
            shortcut_note = f"SHORTCUT FAILED: {error}; reset failed: {reset_error}"[:70]
        try:
            shortcut_recognizer.status = shortcut_note
        except Exception:
            pass
        return reset_succeeded

    while max_frames is None or iterations < max_frames:
        iterations += 1

        for event in hotkeys.poll():
            if event == "stop":
                return
            if event == "pause":
                controller.toggle_pause()

        success, frame = camera.read_frame()
        now = clock()
        # Latency starts when the capture thread produced the frame. Fall back
        # to the read timestamp, then to now, for cameras (or fakes) without one.
        captured_at = getattr(camera, "last_capture_time", 0)
        if not captured_at:
            captured_at = getattr(camera, "last_frame_time", 0) or now

        # Camera has no new frame (it reconnects by itself in its own thread):
        # keep the window and hotkeys alive and let the grace timer run.
        if not success or frame is None:
            status = controller.no_hand(now)
            rebase_scroll(recognizer)
            if status.tracking_lost:
                recognizer.reset()
            if shortcut_recognizer is not None:
                no_frame_reset_succeeded = False
                observe_foreground = getattr(
                    shortcut_controller, "observe_foreground", None
                )
                if observe_foreground is not None:
                    try:
                        observe_foreground()
                    except Exception as error:
                        # MRU sampling must not block stuck-key release.
                        report_shortcut_failure(error, now)
                try:
                    # Keyboard cleanup does not depend on a fresh camera frame.
                    # Release a possibly-held modifier even while capture is
                    # reconnecting, then disarm until a fresh neutral pose.
                    if (shortcut_controller is not None
                            and getattr(shortcut_controller, "release_pending", False)):
                        if not shortcut_controller.release_all():
                            raise OSError(
                                "A previous keyboard key release is still pending; "
                                "no new shortcut was sent"
                            )
                    shortcut_recognizer.reset()
                    shortcut_recovery_required = False
                    no_frame_reset_succeeded = True
                except Exception as error:
                    no_frame_reset_succeeded = report_shortcut_failure(error, now)
                record_shortcut_gap = getattr(shortcut_trace, "record_no_frame", None)
                if callable(record_shortcut_gap):
                    try:
                        # Keep camera gaps explicit: replay must disarm here even
                        # when the dropout is shorter than the recognizer's gap limit.
                        record_shortcut_gap(
                            now, controller.paused, shortcut_recognizer,
                            reset_succeeded=no_frame_reset_succeeded,
                        )
                    except Exception as error:
                        report_shortcut_failure(error, now)
            if trace is not None:
                trace.record_no_frame(
                    now, status, diag, controller, proc_ms=(clock() - now) * 1000.0
                )
            if apply_ui_action(show(None), diag):
                return
            sleep(0.005)
            continue

        frame_h, frame_w = frame.shape[:2]
        shortcut_skip_frame = False
        shortcut_reset_before_process = False
        if (frame_w, frame_h) != frame_size:
            frame_size = (frame_w, frame_h)
            recognizer.set_frame_size(frame_w, frame_h)
        if shortcut_recognizer is not None and (frame_w, frame_h) != shortcut_frame_size:
            try:
                shortcut_recognizer.set_frame_size(frame_w, frame_h)
                shortcut_frame_size = (frame_w, frame_h)
            except Exception as error:
                # Keep the old dimensions so this setup is retried on the
                # next frame instead of silently leaving stale detector size.
                report_shortcut_failure(error, now)
                shortcut_skip_frame = True

        dt = max(now - previous, 1e-6)
        previous = now
        fps = 1.0 / dt if fps == 0.0 else 0.9 * fps + 0.1 * (1.0 / dt)

        # Malformed hands are dropped before anything draws or reads them.
        hands = [h for h in tracker.process(frame) if hand_is_plausible(h)]
        tracker.draw(frame, hands)
        # Route by the MediaPipe handedness label. Never fall back to the
        # left hand when the right hand is absent. Duplicate labels are
        # treated as ambiguous by select_handed_hand().
        hand = select_handed_hand(
            hands, "Right", controller.cfg.min_hand_score
        )
        left_hand = select_handed_hand(
            hands, "Left", SHORTCUT_MIN_HAND_SCORE
        )

        # The left shortcut recognizer/controller is independent of the
        # right-hand mouse recognizer/controller. Pausing the pointer also
        # disarms shortcuts until a fresh neutral pose is shown.
        if shortcut_recognizer is not None and shortcut_controller is not None:
            command = None
            shortcut_execution_result = None
            shortcut_execution_error = ""
            shortcut_execution_duration_ms = None
            shortcut_execution_finished_at = None
            shortcut_step = "skip"
            observe_foreground = getattr(
                shortcut_controller, "observe_foreground", None
            )
            if observe_foreground is not None:
                try:
                    # Keep the MRU list fresh, but never let a telemetry failure
                    # block keyboard cleanup or terminate the mouse loop.
                    observe_foreground()
                except Exception as error:
                    report_shortcut_failure(error, now)

            try:
                # A stuck-key release is safety cleanup, not gesture detection:
                # retry it even if this frame's detector setup failed.
                if getattr(shortcut_controller, "release_pending", False):
                    if not shortcut_controller.release_all():
                        raise OSError(
                            "A previous keyboard key release is still pending; "
                            "no new shortcut was sent"
                        )
                    shortcut_recognizer.reset()
                    shortcut_step = "reset"
                elif shortcut_skip_frame:
                    # The failing frame-size update normally reset the
                    # recognizer; otherwise leave it untouched and retry the
                    # recovery on the next frame.
                    shortcut_step = "reset" if shortcut_reset_before_process else "skip"
                elif shortcut_recovery_required:
                    # Retry a failed reset, then wait for a fresh neutral
                    # pose on a later frame before accepting commands.
                    shortcut_recognizer.reset()
                    shortcut_recovery_required = False
                    shortcut_step = "reset"
                elif left_hand is None or controller.paused:
                    shortcut_recognizer.reset()
                    shortcut_step = "reset"
                else:
                    shortcut_step = (
                        "reset_then_process" if shortcut_reset_before_process else "process"
                    )
                    command = shortcut_recognizer.process(left_hand)
                    if command is not None:
                        execution_started = clock()
                        try:
                            shortcut_execution_result = shortcut_controller.execute(command)
                        except Exception as execution_error:
                            shortcut_execution_error = (
                                f"{type(execution_error).__name__}: {execution_error}"
                            )
                            raise
                        finally:
                            shortcut_execution_finished_at = clock()
                            shortcut_execution_duration_ms = max(
                                0.0,
                                (shortcut_execution_finished_at - execution_started) * 1000.0,
                            )
                        shortcut_note = shortcut_result_text(
                            command, shortcut_execution_result
                        )
                        shortcut_note_until = (
                            shortcut_execution_finished_at + SHORTCUT_NOTE_SHOWN_FOR
                        )
            except Exception as error:
                # Includes detector.observe/process, recognizer.reset,
                # frame-size updates, and keyboard SendInput failures.
                # None of these should terminate the right-hand pointer.
                failure_time = (
                    shortcut_execution_finished_at
                    if shortcut_execution_finished_at is not None else now
                )
                reset_succeeded = report_shortcut_failure(error, failure_time)
                if reset_succeeded:
                    if command is not None and shortcut_step == "process":
                        # The gesture fired before its OS action failed. Replay
                        # that recognition, then reproduce the recovery reset.
                        shortcut_step = "process_then_reset"
                    elif command is not None and shortcut_step == "reset_then_process":
                        shortcut_step = "reset_then_process_then_reset"
                    elif shortcut_step not in (
                        "process_then_reset", "reset_then_process_then_reset"
                    ):
                        shortcut_step = "reset"

            if shortcut_trace is not None:
                try:
                    shortcut_trace.record(
                        now, hands, left_hand is not None and not controller.paused,
                        controller.paused, shortcut_recognizer, command,
                        shortcut_execution_result, shortcut_execution_error,
                        shortcut_execution_duration_ms, "frame", shortcut_step,
                    )
                except Exception as error:
                    report_shortcut_failure(error, now)

        fist = False
        stable = ""
        if hand is None:
            status = controller.no_hand(now)
            rebase_scroll(recognizer)
            if status.tracking_lost:
                recognizer.reset()
            diag.raw_gesture = "NONE"
        else:
            result = recognizer.process(hand)
            stable = result.gesture
            is_fist = getattr(recognizer, "is_fist", None)
            fist = bool(is_fist(hand)) if is_fist is not None else False
            status = controller.update(
                hand, result, lambda: fist,
                frame_w, frame_h, now, dt,
            )
            diag.raw_gesture = getattr(recognizer, "last_raw_gesture", "NONE")

        diag.fist = fist
        diag.stable_gesture = status.label
        diag.pinch_ratio = getattr(controller, "last_pinch_ratio", None)
        diag.min_ratio = getattr(controller, "min_pinch_ratio", None)
        diag.pinch_state = (
            "dragging" if controller.dragging
            else "pinching" if controller.pinching
            else "idle"
        )
        diag.fps = fps
        diag.paused = controller.paused
        diag.latency.add((clock() - captured_at) * 1000.0)

        if trace is not None:
            trace.record(
                now, hand, status, diag, controller,
                stable=stable, proc_ms=(clock() - now) * 1000.0,
            )

        # UIPI check: probing the foreground process token is cheap but not
        # free, and the target changes slowly, so poll it twice a second.
        if elevation_check is not None and (
            elevation_checked_at is None or now - elevation_checked_at >= 0.5
        ):
            diag.warning = ELEVATED_TARGET_WARNING if elevation_check() else None
            elevation_checked_at = now

        # Input Windows refused (SendInput backend counts it): keep it visible.
        rejected = getattr(getattr(controller, "mouse", None), "failures", 0)
        if isinstance(rejected, int) and rejected > rejected_seen:
            rejected_seen = rejected
            rejected_until = now + INPUT_REJECTED_SHOWN_FOR
        if now < rejected_until and diag.warning is None:
            diag.warning = INPUT_REJECTED_WARNING

        # The watchdog released input because a frame stalled: say so for a while.
        tripped = getattr(controller, "watchdog_trips", 0)
        if isinstance(tripped, int) and tripped > watchdog_seen:
            watchdog_seen = tripped
            watchdog_until = now + INPUT_REJECTED_SHOWN_FOR
        if now < watchdog_until and diag.warning is None:
            diag.warning = WATCHDOG_WARNING

        if (
            getattr(controller, "release_pending", False)
            or getattr(controller, "input_safe_to_press", True) is False
        ):
            diag.warning = BUTTON_STUCK_WARNING

        color = (0, 0, 255) if status.label in ("NO HAND", "PAUSED") else (0, 255, 0)
        draw_text(frame, f"Gesture: {status.label}", (20, 100), 0.8, color)

        if status.scroll_direction != "NONE":
            draw_text(frame, f"Scroll: {status.scroll_direction}", (20, 135), 0.7, (255, 255, 0))
        if status.cursor is not None:
            draw_text(frame, f"Cursor: {status.cursor}", (20, 170), 0.6, (255, 0, 0))
        if status.tip is not None:
            draw_text(frame, f"Tip: ({status.tip[0]:.2f}, {status.tip[1]:.2f})", (20, 200), 0.6, (255, 0, 0))
        if shortcut_recognizer is not None:
            left_status = (
                shortcut_recognizer.status if left_hand is not None and not controller.paused
                else "NO LEFT HAND / PAUSED"
            )
            if (shortcut_controller is not None
                    and getattr(shortcut_controller, "release_pending", False)):
                left_status = "KEY RELEASE PENDING - RETRYING"
            elif shortcut_note is not None and now < shortcut_note_until:
                left_status = shortcut_note     # the next frame would overwrite it
            draw_text(frame, f"Left shortcut: {left_status}", (20, 230), 0.55, (255, 200, 0))

        draw_text(frame, f"FPS: {fps:.1f}", (10, 30), 0.7, (0, 255, 0))
        draw_text(frame, f"Hands detected: {len(hands)}", (10, 60), 0.7, (0, 255, 0))
        if hand_label_mode:
            draw_text(frame, f"Hand labels: {hand_label_mode}", (10, 82), 0.5, (0, 255, 0))

        draw_overlay(frame, diag)

        if apply_ui_action(show(frame), diag):
            return


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Camera-only gesture pointer for Windows")
    parser.add_argument("--camera", type=int, default=None, help="camera index (default: first working camera)")
    parser.add_argument(
        "--backend", choices=("pyautogui", "sendinput"), default="pyautogui",
        help="mouse backend (default: pyautogui; sendinput covers all monitors)",
    )
    parser.add_argument(
        "--pinch-threshold", type=float, default=PointerConfig.pinch_threshold,
        help="thumb-index ratio that starts a pinch (default: %(default)s; raise it if pinches are missed)",
    )
    parser.add_argument(
        "--release-threshold", type=float, default=PointerConfig.release_threshold,
        help="ratio that ends a pinch; must be above --pinch-threshold (default: %(default)s)",
    )
    parser.add_argument(
        "--hold-threshold", type=float, default=PointerConfig.hold_threshold,
        help="seconds a pinch must be held to start a drag (default: %(default)s)",
    )
    parser.add_argument(
        "--fist-override", type=float, default=PointerConfig.fist_override_ratio,
        help="ratios tighter than this click even if the hand looks like a fist (default: %(default)s = disabled)",
    )
    parser.add_argument(
        "--right-pinch-timeout", type=float, default=PointerConfig.right_pinch_timeout,
        help="seconds the thumb and middle finger may stay together before the pinch "
             "stops counting as a click (default: %(default)s; raise it if slow, "
             "deliberate right clicks are being dropped)",
    )
    parser.add_argument(
        "--right-release-fist-guard", action="store_true",
        help="also drop a right click whose pinch opens while the hand looks like a "
             "fist (default: off; the fist test then only decides whether a pinch may start)",
    )
    parser.add_argument(
        "--watchdog-seconds", type=float, default=WATCHDOG_DEFAULT_SECONDS,
        help="release a held button / pinch when no frame was processed for this long "
             f"(default: %(default)s; allowed {WATCHDOG_MIN_SECONDS:g} s to "
             f"{WATCHDOG_MAX_SECONDS:g} s)",
    )
    parser.add_argument(
        "--no-watchdog", action="store_true",
        help="turn the stalled-loop watchdog off",
    )
    parser.add_argument(
        "--pinch-confirm-frames", type=int, default=PointerConfig.pinch_confirm_frames,
        help="consecutive frames a pinch must be seen before it counts "
             "(default: %(default)s; 2-3 rejects one-frame glitches but adds ~33 ms per frame at 30 fps)",
    )
    parser.add_argument(
        "--min-hand-score", type=float, default=PointerConfig.min_hand_score,
        help="ignore hands whose left/right confidence is below this (default: %(default)s = off; "
             "the old behaviour was 0.6)",
    )
    parser.add_argument(
        "--hand-labels", choices=tuple(HAND_LABEL_MODES), default=DEFAULT_HAND_LABELS,
        help="how MediaPipe's Left/Right labels map to your physical hands "
             "(default: %(default)s). If your right hand is labelled Left on the "
             "camera window, use the other value",
    )
    parser.add_argument(
        "--trace", metavar="FILE", default=None,
        help="write every frame's gesture state and every mouse event to this CSV file "
             "(to find out why a click did not work)",
    )
    parser.add_argument(
        "--shortcut-trace", metavar="FILE", default=None,
        help="write one row per frame for the LEFT hand (hands seen, routing, "
             "per-finger state, confidence, angle and reach) to this CSV file",
    )
    return parser


def config_from_args(args) -> PointerConfig:
    """Turn the tuning flags into a validated PointerConfig."""
    return PointerConfig(
        pinch_threshold=args.pinch_threshold,
        release_threshold=args.release_threshold,
        hold_threshold=args.hold_threshold,
        fist_override_ratio=args.fist_override,
        min_hand_score=args.min_hand_score,
        pinch_confirm_frames=args.pinch_confirm_frames,
        right_pinch_timeout=args.right_pinch_timeout,
        right_release_fist_guard=args.right_release_fist_guard,
    )


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = config_from_args(args)
    except ValueError as error:
        print(f"Invalid gesture settings: {error}")
        return 2

    try:
        watchdog_seconds = (
            None if args.no_watchdog else check_watchdog_seconds(args.watchdog_seconds)
        )
    except ValueError as error:
        print(f"Invalid watchdog setting: {error}")
        return 2

    try:
        mouse = create_mouse(args.backend)
    except RuntimeError as error:
        print(error)
        return 2

    notice = backend_notice(mouse)
    if notice:
        print(notice)

    engine = load_engine()
    engine.configure(FILTER_MIN_CUTOFF, FILTER_BETA, FILTER_D_CUTOFF)

    screen = mouse.size()
    print(f"Screen resolution: {screen[0]}x{screen[1]}")

    trace = None
    if args.trace:
        mouse = TracingMouse(mouse)           # forwards every call unchanged
        meta = {
            "backend": args.backend,
            "acknowledges_input": mouse.acknowledges_input,
            "screen": list(screen),
            "watchdog_seconds": watchdog_seconds,
            "config": dataclasses.asdict(config),
        }
        try:
            trace = FrameTrace(args.trace, mouse, meta=meta)
        except OSError as error:
            print(f"Cannot write the trace file: {error}")
            return 2
        print(f"Trace: writing every frame to {args.trace}")

    shortcut_trace = None
    if args.shortcut_trace:
        try:
            shortcut_trace = ShortcutTrace(args.shortcut_trace)
        except OSError as error:
            print(f"Cannot write the shortcut trace file: {error}")
            if trace is not None:
                trace.close()
            return 2
        print(f"Shortcut trace: writing every frame to {args.shortcut_trace}")

    camera = tracker = controller = watchdog = shortcut_controller = None
    exit_code = 0

    try:
        camera = open_camera(args.camera)
        tracker = HandTracker(max_hands=2, mirrored=HAND_LABEL_MODES[args.hand_labels])
        recognizer = GestureRecognizer()
        controller = PointerController(mouse, engine, screen, config)
        shortcut_recognizer = ShortcutRecognizer()
        shortcut_controller = ShortcutController()
        watchdog = make_watchdog(controller, watchdog_seconds)
        if watchdog is not None:
            watchdog.start()

        print(
            "Running. Q = quit, Ctrl+Alt+Q = quit anywhere, "
            "Ctrl+Alt+P = pause/resume, D = diagnostics overlay."
        )
        print(
            f"Pinch: start < {config.pinch_threshold:.2f}, "
            f"release > {config.release_threshold:.2f}, "
            f"hold {config.hold_threshold:.2f} s, "
            f"fist override {config.fist_override_ratio:.2f}"
        )
        print(
            f"Hand labels: {args.hand_labels} (physical right hand must show as 'Right'; "
            "if not, restart with --hand-labels "
            f"{'as-is' if args.hand_labels == 'swap' else 'swap'}). "
            "Two-hand mode: Right hand = mouse; Left hand = shortcuts. "
            f"Left-hand label confidence minimum = {SHORTCUT_MIN_HAND_SCORE:.2f}. "
            "Show an open palm to arm shortcuts; open palm again after each action."
        )
        run_loop(
            camera, tracker, recognizer, controller, Hotkeys(), cv2_show,
            elevation_check=foreground_is_elevated, trace=trace,
            shortcut_recognizer=shortcut_recognizer,
            shortcut_controller=shortcut_controller,
            hand_label_mode=args.hand_labels,
            shortcut_trace=shortcut_trace,
        )

    except KeyboardInterrupt:
        pass
    except Exception as error:
        exit_code = 1
        if type(error).__name__ == "FailSafeException":
            print("Stopped by the PyAutoGUI fail-safe (mouse moved to the top-left corner).")
        else:
            print("Error:", error)
            traceback.print_exc()
    finally:
        # Stop the watchdog first so it cannot race the final release below.
        if watchdog is not None:
            watchdog.stop()
        # Always release the mouse button when the application closes.
        if controller is not None:
            controller.release_all()
        # A partial keyboard SendInput batch can leave modifier keys down.
        # Retry releases during shutdown too; never mask the original exit.
        if shortcut_controller is not None:
            try:
                for _ in range(3):
                    if shortcut_controller.release_all():
                        break
                if shortcut_controller.release_pending:
                    print("Warning: keyboard key release is still pending at shutdown.")
            except Exception as error:
                print(f"Warning: could not confirm keyboard key release: {error}")
        if trace is not None:
            trace.close()
        if shortcut_trace is not None:
            shortcut_trace.close()
        if tracker is not None:
            tracker.close()
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()
        print("Application closed.")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
