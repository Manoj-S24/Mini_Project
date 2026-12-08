"""Optional per-frame CSV log for the left-hand shortcut path.

Enabled only with --shortcut-trace FILE. It records which hands MediaPipe saw
(final label and score), whether the left hand was routed to the shortcut
recognizer, and what the finger detector decided for each finger. It never
writes camera images. A write failure disables the trace; it never raises into
the camera loop.
"""

from __future__ import annotations

import csv

from shortcut_finger_detector import FINGER_NAMES

COLUMNS = (
    ["t", "hands_seen", "left_routed", "paused", "armed", "status", "command",
     "pattern", "uncertain"]
    + [f"{name}_{field}" for name in FINGER_NAMES
       for field in ("state", "conf", "reason", "angle", "ratio")]
    + ["execution_outcome", "execution_message", "execution_target",
       "execution_error", "execution_duration_ms", "frame_kind", "recognizer_step"]
)


def _state_text(state) -> str:
    return "" if state is None else ("1" if state else "0")


class ShortcutTrace:
    def __init__(self, path: str, flush_every: int = 30) -> None:
        self._file = open(path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(COLUMNS)
        self._flush_every = max(1, flush_every)
        self._rows = 0
        self.failed = False

    def record(
        self, t, hands, left_routed, paused, recognizer, command=None,
        execution_result=None, execution_error="", execution_duration_ms=None,
        frame_kind="frame", recognizer_step="process",
    ) -> None:
        if self.failed:
            return
        try:
            seen = "|".join(
                f"{getattr(h, 'handedness', '?')}:{float(getattr(h, 'score', 0.0)):.2f}"
                for h in hands
            )
            obs = getattr(recognizer, "last_observation", None) if left_routed else None
            row = [
                f"{t:.3f}", seen, int(bool(left_routed)), int(bool(paused)),
                int(bool(getattr(recognizer, "armed", False))),
                getattr(recognizer, "status", ""), command or "",
                (obs.pattern or "") if obs is not None else "",
                ";".join(obs.uncertain_fingers) if obs is not None else "",
            ]
            for index in range(len(FINGER_NAMES)):
                if obs is None:
                    row += ["", "", "", "", ""]
                    continue
                measured = obs.measures[index] if index < len(obs.measures) else None
                row += [
                    _state_text(obs.states[index]), f"{obs.confidence[index]:.2f}",
                    obs.reasons[index] if index < len(obs.reasons) else "",
                    "" if measured is None else f"{measured[0]:.1f}",
                    "" if measured is None else f"{measured[1]:.3f}",
                ]
            row.extend([
                getattr(execution_result, "outcome", "") or "",
                getattr(execution_result, "message", "") or "",
                (
                    f"0x{int(execution_result.target):X}"
                    if getattr(execution_result, "target", None) is not None else ""
                ),
                str(execution_error or ""),
                (
                    f"{float(execution_duration_ms):.3f}"
                    if execution_duration_ms is not None else ""
                ),
                str(frame_kind), str(recognizer_step),
            ])
            self._writer.writerow(row)
            self._rows += 1
            if self._rows % self._flush_every == 0:
                self._file.flush()
        except Exception:
            self.failed = True

    def record_no_frame(
        self, t, paused, recognizer, reset_succeeded: bool = True,
    ) -> None:
        """Record a camera gap and whether its recognizer reset succeeded."""
        self.record(
            t, (), False, paused, recognizer, frame_kind="no_frame",
            recognizer_step="reset" if reset_succeeded else "skip",
        )

    def close(self) -> None:
        try:
            self._file.flush()
            self._file.close()
        except Exception:
            pass
