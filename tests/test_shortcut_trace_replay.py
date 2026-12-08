"""Offline parity tests for replaying the left-hand shortcut trace."""

import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PYTHON_DIR = Path(__file__).resolve().parents[1] / "python"
sys.path.insert(0, str(PYTHON_DIR))

from replay_shortcut_trace import TraceFormatError, replay_shortcut_trace  # noqa: E402
from shortcut_finger_detector import FingerObservation, FINGER_NAMES  # noqa: E402
from shortcut_recognizer import NEUTRAL_POSE, ShortcutRecognizer  # noqa: E402
from shortcut_trace import COLUMNS, ShortcutTrace  # noqa: E402


class ObservationDetector:
    def observe(self, hand):
        return hand.observation

    def reset(self):
        pass

    def set_frame_size(self, width, height):
        pass


def observation(pose):
    states = tuple(pose)
    confidence = tuple(1.0 if state is not None else 0.0 for state in states)
    reasons = tuple(
        "AMBIGUOUS" if state is None else "EXTENDED" if state else "FOLDED"
        for state in states
    )
    measures = tuple(
        None if state is None else (175.0, 0.95) if state else (95.0, 0.25)
        for state in states
    )
    return FingerObservation(states, confidence, reasons, measures)


def record_frame(trace, recognizer, timestamp, pose, *, left_routed=True, paused=False):
    command = None
    if left_routed and not paused:
        command = recognizer.process(
            SimpleNamespace(observation=observation(pose)), now=timestamp
        )
        step = "process"
    else:
        recognizer.reset()
        step = "reset"
    trace.record(
        timestamp, [], left_routed, paused, recognizer, command,
        recognizer_step=step,
    )
    return command


def test_new_trace_replays_the_same_confirmed_command(tmp_path):
    path = tmp_path / "left.csv"
    recognizer = ShortcutRecognizer(ObservationDetector())
    trace = ShortcutTrace(str(path))
    record_frame(trace, recognizer, 0.00, NEUTRAL_POSE)
    record_frame(trace, recognizer, 0.14, NEUTRAL_POSE)
    record_frame(trace, recognizer, 0.28, NEUTRAL_POSE)

    minimize = (False, True, False, False, False)
    fired = [
        record_frame(trace, recognizer, timestamp, minimize)
        for timestamp in (0.40, 0.52, 0.64, 0.76)
    ]
    trace.close()

    assert fired == [None, None, None, "MINIMIZE_ACTIVE"]
    report = replay_shortcut_trace(path)
    assert [event.command for event in report.commands] == ["MINIMIZE_ACTIVE"]
    assert report.mismatches == ()
    assert report.frame_rows == 7
    assert report.no_frame_rows == 0


def test_camera_dropout_is_recorded_and_replay_requires_a_new_neutral_pose(tmp_path):
    path = tmp_path / "dropout.csv"
    recognizer = ShortcutRecognizer(ObservationDetector())
    trace = ShortcutTrace(str(path))
    record_frame(trace, recognizer, 0.00, NEUTRAL_POSE)
    record_frame(trace, recognizer, 0.14, NEUTRAL_POSE)
    record_frame(trace, recognizer, 0.28, NEUTRAL_POSE)

    minimize = (False, True, False, False, False)
    record_frame(trace, recognizer, 0.40, minimize)
    record_frame(trace, recognizer, 0.52, minimize)

    # Match main.run_loop: it resets after a camera gap, then stores a special row.
    recognizer.reset()
    trace.record_no_frame(0.60, False, recognizer)

    # A fresh open-palm dwell is required after tracking resumes.
    for timestamp in (0.70, 0.84, 0.98):
        record_frame(trace, recognizer, timestamp, NEUTRAL_POSE)
    fired = [
        record_frame(trace, recognizer, timestamp, minimize)
        for timestamp in (1.10, 1.22, 1.34, 1.46, 1.58)
    ]
    trace.close()

    assert fired == [None, None, None, None, "MINIMIZE_ACTIVE"]
    report = replay_shortcut_trace(path)
    assert report.no_frame_rows == 1
    assert [event.command for event in report.commands] == ["MINIMIZE_ACTIVE"]
    assert report.mismatches == ()


def test_replay_honours_reset_then_process_and_process_then_reset_steps(tmp_path):
    path = tmp_path / "steps.csv"
    recognizer = ShortcutRecognizer(ObservationDetector())
    trace = ShortcutTrace(str(path))

    # Reset before processing is what the live loop does after a telemetry
    # failure whose recovery reset succeeded on the same frame.
    recognizer.reset()
    first = recognizer.process(
        SimpleNamespace(observation=observation(NEUTRAL_POSE)), now=0.0
    )
    trace.record(0.0, [], True, False, recognizer, first,
                 recognizer_step="reset_then_process")

    for timestamp in (0.14, 0.28):
        record_frame(trace, recognizer, timestamp, NEUTRAL_POSE)

    # If the OS action fails after a command was recognized, main resets the
    # recognizer after recording the command. Replay must keep that command.
    minimize = (False, True, False, False, False)
    for timestamp in (0.40, 0.52, 0.64):
        record_frame(trace, recognizer, timestamp, minimize)
    recognizer.process(
        SimpleNamespace(observation=observation(minimize)), now=0.76
    )
    trace.record(0.76, [], True, False, recognizer, "MINIMIZE_ACTIVE",
                 recognizer_step="process_then_reset")
    recognizer.reset()
    trace.close()

    report = replay_shortcut_trace(path)
    assert [event.command for event in report.commands] == ["MINIMIZE_ACTIVE"]
    assert report.mismatches == ()


def test_replay_remains_compatible_with_old_csv_without_new_columns(tmp_path):
    source = tmp_path / "current.csv"
    recognizer = ShortcutRecognizer(ObservationDetector())
    trace = ShortcutTrace(str(source))
    for timestamp in (0.0, 0.14, 0.28):
        record_frame(trace, recognizer, timestamp, NEUTRAL_POSE)
    trace.close()

    # Original trace layout ends after the per-finger diagnostic columns.
    legacy_columns = list(COLUMNS[:9]) + [
        f"{finger}_{field}"
        for finger in FINGER_NAMES
        for field in ("state", "conf", "reason", "angle", "ratio")
    ]
    legacy_path = tmp_path / "legacy.csv"
    with source.open(newline="", encoding="utf-8") as src:
        rows = list(csv.DictReader(src))
    with legacy_path.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=legacy_columns)
        writer.writeheader()
        writer.writerows({key: row[key] for key in legacy_columns} for row in rows)

    report = replay_shortcut_trace(legacy_path)
    assert report.frame_rows == 3
    assert report.no_frame_rows == 0
    assert report.mismatches == ()


def test_replay_rejects_non_monotonic_or_malformed_trace_rows(tmp_path):
    path = tmp_path / "bad.csv"
    recognizer = ShortcutRecognizer(ObservationDetector())
    trace = ShortcutTrace(str(path))
    record_frame(trace, recognizer, 0.2, NEUTRAL_POSE)
    record_frame(trace, recognizer, 0.1, NEUTRAL_POSE)
    trace.close()

    with pytest.raises(TraceFormatError, match="non-decreasing"):
        replay_shortcut_trace(path)

    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    rows[0]["t"] = "not-a-time"
    malformed = tmp_path / "malformed.csv"
    with malformed.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(TraceFormatError, match="not numeric"):
        replay_shortcut_trace(malformed)


def test_non_routed_frames_reset_recognizer_without_firing(tmp_path):
    path = tmp_path / "routing.csv"
    recognizer = ShortcutRecognizer(ObservationDetector())
    trace = ShortcutTrace(str(path))
    for timestamp in (0.0, 0.14, 0.28):
        record_frame(trace, recognizer, timestamp, NEUTRAL_POSE)
    minimize = (False, True, False, False, False)
    record_frame(trace, recognizer, 0.40, minimize)
    record_frame(trace, recognizer, 0.52, minimize, left_routed=False)
    for timestamp in (0.64, 0.76, 0.88, 1.00):
        record_frame(trace, recognizer, timestamp, minimize)
    trace.close()

    report = replay_shortcut_trace(path)
    assert report.commands == ()
    assert report.mismatches == ()


def test_trace_records_explicit_frame_and_recognizer_step_defaults(tmp_path):
    path = tmp_path / "defaults.csv"
    recognizer = SimpleNamespace(status="ARMED", armed=True, last_observation=None)
    trace = ShortcutTrace(str(path))
    trace.record(1.0, [], False, False, recognizer)
    trace.record_no_frame(1.1, False, recognizer)
    trace.close()

    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["frame_kind"] == "frame"
    assert rows[0]["recognizer_step"] == "process"
    assert rows[1]["frame_kind"] == "no_frame"
    assert rows[1]["recognizer_step"] == "reset"


def test_no_frame_trace_can_preserve_candidate_when_reset_failed(tmp_path):
    path = tmp_path / "reset-failed.csv"
    recognizer = ShortcutRecognizer(ObservationDetector())
    trace = ShortcutTrace(str(path))
    record_frame(trace, recognizer, 0.00, NEUTRAL_POSE)
    record_frame(trace, recognizer, 0.14, NEUTRAL_POSE)
    record_frame(trace, recognizer, 0.28, NEUTRAL_POSE)

    minimize = (False, True, False, False, False)
    record_frame(trace, recognizer, 0.40, minimize)
    # The reset failed, so the live recognizer keeps its pending candidate.
    trace.record_no_frame(0.45, False, recognizer, reset_succeeded=False)
    fired = [
        record_frame(trace, recognizer, timestamp, minimize)
        for timestamp in (0.52, 0.64, 0.76)
    ]
    trace.close()

    assert fired == [None, None, "MINIMIZE_ACTIVE"]
    report = replay_shortcut_trace(path)
    assert report.no_frame_rows == 1
    assert [event.command for event in report.commands] == ["MINIMIZE_ACTIVE"]
    assert report.mismatches == ()

