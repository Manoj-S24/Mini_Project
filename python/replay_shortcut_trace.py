"""Replay a left-hand shortcut CSV without sending keyboard or mouse input.

The replay uses the recorded per-finger states/confidence values, not camera
images. This isolates the temporal shortcut recognizer from MediaPipe and the
Windows action controller, making it useful for checking pose timing and
neutral re-arming against a real session.

Usage::

    python python/replay_shortcut_trace.py left.csv
    python python/replay_shortcut_trace.py left.csv --strict

Older trace files without ``frame_kind`` remain readable. They cannot express
short camera dropouts that were not recorded, so only new traces can reproduce
those resets exactly.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from shortcut_finger_detector import FINGER_NAMES, FingerObservation
from shortcut_recognizer import ShortcutRecognizer


@dataclass(frozen=True)
class ReplayedCommand:
    row_number: int
    timestamp: float
    command: str


@dataclass(frozen=True)
class ReplayMismatch:
    row_number: int
    timestamp: float
    recorded: str
    replayed: str


@dataclass(frozen=True)
class ReplayReport:
    rows: int
    frame_rows: int
    no_frame_rows: int
    routed_rows: int
    commands: tuple[ReplayedCommand, ...]
    mismatches: tuple[ReplayMismatch, ...]


class TraceFormatError(ValueError):
    """A shortcut trace row is missing or contains invalid replay data."""


class _RecordedObservationDetector:
    """Adapter that returns an observation attached to each replay row."""

    def observe(self, hand) -> FingerObservation:
        observation = getattr(hand, "observation", None)
        if not isinstance(observation, FingerObservation):
            raise TypeError("replay row does not contain a FingerObservation")
        return observation

    def reset(self) -> None:
        # The observations are stateless data; ShortcutRecognizer owns timing.
        return None

    def set_frame_size(self, width: int, height: int) -> None:
        # Recorded geometry is already expressed as finger states.
        return None


def _required(row: dict[str, str | None], name: str, line: int) -> str:
    value = row.get(name)
    if value is None:
        raise TraceFormatError(f"line {line}: missing required column {name!r}")
    return value.strip()


def _parse_bool(value: str, field: str, line: int) -> bool:
    normalized = value.strip().lower()
    if normalized in ("1", "true"):
        return True
    if normalized in ("0", "false"):
        return False
    raise TraceFormatError(
        f"line {line}: {field} must be 0 or 1, got {value!r}"
    )


def _parse_optional_float(value: str, field: str, line: int) -> float | None:
    if not value.strip():
        return None
    try:
        number = float(value)
    except ValueError as exc:
        raise TraceFormatError(
            f"line {line}: {field} is not numeric: {value!r}"
        ) from exc
    if not math.isfinite(number):
        raise TraceFormatError(f"line {line}: {field} must be finite")
    return number


def _observation_from_row(
    row: dict[str, str | None], line: int,
) -> FingerObservation:
    states: list[bool | None] = []
    confidences: list[float] = []
    reasons: list[str] = []
    measures: list[tuple[float, float] | None] = []

    for name in FINGER_NAMES:
        state_text = _required(row, f"{name}_state", line)
        if state_text == "":
            state = None
        elif state_text == "1":
            state = True
        elif state_text == "0":
            state = False
        else:
            raise TraceFormatError(
                f"line {line}: {name}_state must be blank, 0 or 1"
            )

        confidence_text = _required(row, f"{name}_conf", line)
        confidence = _parse_optional_float(
            confidence_text, f"{name}_conf", line
        )
        if confidence is None or not 0.0 <= confidence <= 1.0:
            raise TraceFormatError(
                f"line {line}: {name}_conf must be between 0 and 1"
            )

        reason = _required(row, f"{name}_reason", line)
        angle = _parse_optional_float(
            _required(row, f"{name}_angle", line), f"{name}_angle", line
        )
        ratio = _parse_optional_float(
            _required(row, f"{name}_ratio", line), f"{name}_ratio", line
        )
        if (angle is None) != (ratio is None):
            raise TraceFormatError(
                f"line {line}: {name} angle and ratio must both be present or blank"
            )

        states.append(state)
        confidences.append(confidence)
        reasons.append(reason)
        measures.append(None if angle is None else (angle, ratio))

    return FingerObservation(
        tuple(states), tuple(confidences), tuple(reasons), tuple(measures)
    )


def replay_shortcut_trace(path: str | Path) -> ReplayReport:
    """Run the shortcut recognizer over a trace and compare its commands.

    No ShortcutController, SendInput sender, PyAutoGUI backend, or Windows API
    is instantiated. Recorded no-frame rows and non-routed/paused rows reset
    the recognizer exactly as the live camera loop does.
    """
    trace_path = Path(path)
    commands: list[ReplayedCommand] = []
    mismatches: list[ReplayMismatch] = []
    total_rows = frame_rows = no_frame_rows = routed_rows = 0
    last_timestamp: float | None = None
    recognizer = ShortcutRecognizer(_RecordedObservationDetector())

    with trace_path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise TraceFormatError("trace has no CSV header")
        required_columns = {"t", "left_routed", "paused", "command"}
        missing = required_columns.difference(reader.fieldnames)
        if missing:
            raise TraceFormatError(
                "trace is missing required columns: " + ", ".join(sorted(missing))
            )

        for line_number, row in enumerate(reader, start=2):
            total_rows += 1
            timestamp_text = _required(row, "t", line_number)
            try:
                timestamp = float(timestamp_text)
            except ValueError as exc:
                raise TraceFormatError(
                    f"line {line_number}: t is not numeric: {timestamp_text!r}"
                ) from exc
            if not math.isfinite(timestamp):
                raise TraceFormatError(f"line {line_number}: t must be finite")
            if last_timestamp is not None and timestamp < last_timestamp:
                raise TraceFormatError(
                    f"line {line_number}: timestamps must be non-decreasing"
                )
            last_timestamp = timestamp

            frame_kind = (row.get("frame_kind") or "frame").strip().lower()
            if frame_kind == "no_frame":
                no_frame_rows += 1
                no_frame_step = (row.get("recognizer_step") or "reset").strip().lower()
                if no_frame_step == "reset":
                    recognizer.reset()
                elif no_frame_step != "skip":
                    raise TraceFormatError(
                        f"line {line_number}: no-frame recognizer_step must be 'reset' or 'skip'"
                    )
                continue
            if frame_kind != "frame":
                raise TraceFormatError(
                    f"line {line_number}: unsupported frame_kind {frame_kind!r}"
                )
            frame_rows += 1

            left_routed = _parse_bool(
                _required(row, "left_routed", line_number), "left_routed", line_number
            )
            paused = _parse_bool(
                _required(row, "paused", line_number), "paused", line_number
            )
            recorded_command = _required(row, "command", line_number)

            recognizer_step = (row.get("recognizer_step") or "process").strip().lower()
            allowed_steps = {
                "process", "reset", "skip", "reset_then_process", "process_then_reset",
                "reset_then_process_then_reset",
            }
            if recognizer_step not in allowed_steps:
                raise TraceFormatError(
                    f"line {line_number}: unsupported recognizer_step {recognizer_step!r}"
                )

            replayed_command = ""
            if recognizer_step == "reset":
                recognizer.reset()
            elif recognizer_step == "skip":
                # The live loop intentionally did not feed this frame to the
                # recognizer (for example, while retrying failed setup).
                pass
            else:
                if recognizer_step == "reset_then_process":
                    recognizer.reset()
                if not left_routed or paused:
                    # Older traces do not have recognizer_step. Their routing
                    # columns remain sufficient to reproduce the usual reset.
                    recognizer.reset()
                else:
                    routed_rows += 1
                    observation = _observation_from_row(row, line_number)
                    replayed_command = recognizer.process(
                        SimpleNamespace(observation=observation), now=timestamp
                    ) or ""
                if recognizer_step in (
                    "process_then_reset", "reset_then_process_then_reset"
                ):
                    recognizer.reset()

            if replayed_command:
                commands.append(
                    ReplayedCommand(line_number, timestamp, replayed_command)
                )
            if replayed_command != recorded_command:
                mismatches.append(
                    ReplayMismatch(
                        line_number, timestamp, recorded_command, replayed_command
                    )
                )

    return ReplayReport(
        total_rows, frame_rows, no_frame_rows, routed_rows,
        tuple(commands), tuple(mismatches),
    )


def _print_report(report: ReplayReport) -> None:
    print(
        f"Rows: {report.rows} total; {report.frame_rows} frames; "
        f"{report.no_frame_rows} camera gaps; {report.routed_rows} left-hand frames"
    )
    print(f"Replayed commands: {len(report.commands)}")
    for event in report.commands:
        print(f"  {event.timestamp:9.3f}s  {event.command}")
    compared = report.frame_rows
    matches = compared - len(report.mismatches)
    print(f"Replay parity: {matches}/{compared} frame rows match")
    if report.mismatches:
        print("Mismatches:")
        for item in report.mismatches:
            expected = item.recorded or "<none>"
            actual = item.replayed or "<none>"
            print(
                f"  line {item.row_number} at {item.timestamp:.3f}s: "
                f"recorded={expected}, replayed={actual}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay left-hand shortcut recognition from CSV without OS input"
    )
    parser.add_argument("trace", type=Path, help="CSV written by --shortcut-trace")
    parser.add_argument(
        "--strict", action="store_true",
        help="return exit code 1 when replayed commands differ from recorded commands",
    )
    args = parser.parse_args(argv)
    try:
        report = replay_shortcut_trace(args.trace)
    except (OSError, TraceFormatError) as error:
        parser.exit(2, f"Error: {error}\n")
    _print_report(report)
    return 1 if args.strict and report.mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
