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
import sys
import time
import traceback

import cv2

from camera import Camera
from cursor_filter import load_engine
from diagnostics import DiagnosticsState, draw_overlay
from gesture_recognizer import GestureRecognizer
from hand_tracker import HandTracker, select_hand
from pointer_controller import PointerConfig, PointerController
from win_input import Hotkeys, create_mouse, foreground_is_elevated

WINDOW_TITLE = "Universal Gesture Pointer"
ELEVATED_TARGET_WARNING = "Target window is elevated: run as Administrator"

# One Euro filter tuning (see cursor_filter.py). Measured on the project's C
# engine at 30 fps: beta 8 -> 44 ms lag when pointing slowly; beta 15 -> 28 ms
# for about 0.1 px more jitter on a 1920 px screen. Set FILTER_BETA = 8.0 to
# get back the previous feel.
FILTER_MIN_CUTOFF = 1.2
FILTER_BETA = 15.0
FILTER_D_CUTOFF = 1.0


def draw_text(frame, text, origin, scale, color):
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def usable_hand(hands, min_score):
    """Most confident hand, or None if it is not trustworthy enough."""
    hand = select_hand(hands)
    if hand is None or hand.score < min_score:
        return None
    return hand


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
             diagnostics=None, elevation_check=None) -> None:
    """The real-time loop. All collaborators are injected so it can be tested."""
    frame_size = (0, 0)
    fps = 0.0
    previous = clock()
    iterations = 0
    diag = diagnostics if diagnostics is not None else DiagnosticsState()
    diag.engine = getattr(getattr(controller, "engine", None), "name", "python")
    elevation_checked_at = None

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
            if status.tracking_lost:
                recognizer.reset()
            if apply_ui_action(show(None), diag):
                return
            sleep(0.005)
            continue

        frame_h, frame_w = frame.shape[:2]
        if (frame_w, frame_h) != frame_size:
            frame_size = (frame_w, frame_h)
            recognizer.set_frame_size(frame_w, frame_h)

        dt = max(now - previous, 1e-6)
        previous = now
        fps = 1.0 / dt if fps == 0.0 else 0.9 * fps + 0.1 * (1.0 / dt)

        hands = tracker.process(frame)
        tracker.draw(frame, hands)
        hand = usable_hand(hands, controller.cfg.min_hand_score)

        fist = False
        if hand is None:
            status = controller.no_hand(now)
            if status.tracking_lost:
                recognizer.reset()
            diag.raw_gesture = "NONE"
        else:
            result = recognizer.process(hand)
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

        # UIPI check: probing the foreground process token is cheap but not
        # free, and the target changes slowly, so poll it twice a second.
        if elevation_check is not None and (
            elevation_checked_at is None or now - elevation_checked_at >= 0.5
        ):
            diag.warning = ELEVATED_TARGET_WARNING if elevation_check() else None
            elevation_checked_at = now

        color = (0, 0, 255) if status.label in ("NO HAND", "PAUSED") else (0, 255, 0)
        draw_text(frame, f"Gesture: {status.label}", (20, 100), 0.8, color)

        if status.scroll_direction != "NONE":
            draw_text(frame, f"Scroll: {status.scroll_direction}", (20, 135), 0.7, (255, 255, 0))
        if status.cursor is not None:
            draw_text(frame, f"Cursor: {status.cursor}", (20, 170), 0.6, (255, 0, 0))
        if status.tip is not None:
            draw_text(frame, f"Tip: ({status.tip[0]:.2f}, {status.tip[1]:.2f})", (20, 200), 0.6, (255, 0, 0))

        draw_text(frame, f"FPS: {fps:.1f}", (10, 30), 0.7, (0, 255, 0))
        draw_text(frame, f"Hands detected: {len(hands)}", (10, 60), 0.7, (0, 255, 0))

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
    return parser


def config_from_args(args) -> PointerConfig:
    """Turn the tuning flags into a validated PointerConfig."""
    return PointerConfig(
        pinch_threshold=args.pinch_threshold,
        release_threshold=args.release_threshold,
        hold_threshold=args.hold_threshold,
        fist_override_ratio=args.fist_override,
    )


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = config_from_args(args)
    except ValueError as error:
        print(f"Invalid gesture settings: {error}")
        return 2

    try:
        mouse = create_mouse(args.backend)
    except RuntimeError as error:
        print(error)
        return 2

    engine = load_engine()
    engine.configure(FILTER_MIN_CUTOFF, FILTER_BETA, FILTER_D_CUTOFF)

    screen = mouse.size()
    print(f"Screen resolution: {screen[0]}x{screen[1]}")

    camera = tracker = controller = None
    exit_code = 0

    try:
        camera = open_camera(args.camera)
        tracker = HandTracker(max_hands=1, mirrored=True)
        recognizer = GestureRecognizer()
        controller = PointerController(mouse, engine, screen, config)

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
        run_loop(
            camera, tracker, recognizer, controller, Hotkeys(), cv2_show,
            elevation_check=foreground_is_elevated,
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
        # Always release the mouse button when the application closes.
        if controller is not None:
            controller.release_all()
        if tracker is not None:
            tracker.close()
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()
        print("Application closed.")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
