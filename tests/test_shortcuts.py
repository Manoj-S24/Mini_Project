from dataclasses import dataclass
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from shortcut_controller import (
    SHORTCUT_KEYS,
    ShortcutController,
    WindowsShortcutSender,
    INPUT_KEYBOARD,
    KEYEVENTF_KEYUP,
    _INPUT,
)
from shortcut_finger_detector import FingerObservation
from shortcut_recognizer import (
    COMMAND_TO_POSE,
    NEUTRAL_POSE,
    POSE_TO_COMMAND,
    ShortcutRecognizer,
)


class FakeDetector:
    def __init__(self):
        self.reset_count = 0

    def observe(self, hand):
        pose = hand.pose
        return FingerObservation(tuple(pose), tuple(1.0 for _ in pose))

    def reset(self):
        self.reset_count += 1


class RecordingSender:
    def __init__(self):
        self.calls = []

    def send(self, keys):
        self.calls.append(tuple(keys))


class FakeUser32:
    def __init__(self, inserted=None, cleanup_inserted=None):
        self.calls = []
        self.inserted = inserted
        self.cleanup_inserted = cleanup_inserted

    def SendInput(self, count, events, size):
        captured = [(events[i].type, events[i].ki.wVk, events[i].ki.dwFlags) for i in range(count)]
        self.calls.append((count, size, captured))
        result = self.inserted if len(self.calls) == 1 else self.cleanup_inserted
        return count if result is None else result


def new_recognizer(**kwargs):
    return ShortcutRecognizer(FakeDetector(), **kwargs)


def feed(recognizer, pattern, times):
    result = None
    for timestamp in times:
        result = recognizer.process(SimpleNamespace(pose=pattern), now=timestamp) or result
    return result


def arm(recognizer, start=0.0):
    result = feed(recognizer, NEUTRAL_POSE, [start, start + 0.14, start + 0.28])
    assert result is None
    assert recognizer.armed


@pytest.mark.parametrize("pattern,command", list(POSE_TO_COMMAND.items()))
def test_each_requested_binary_pattern_maps_to_exact_command(pattern, command):
    assert len(pattern) == 5
    assert POSE_TO_COMMAND[pattern] == command
    assert COMMAND_TO_POSE[command] == pattern


def test_exactly_six_commands_and_neutral_is_not_a_command():
    assert len(POSE_TO_COMMAND) == 6
    assert len(set(POSE_TO_COMMAND.values())) == 6
    assert NEUTRAL_POSE not in POSE_TO_COMMAND


@pytest.mark.parametrize("pattern,command", list(POSE_TO_COMMAND.items()))
def test_command_fires_once_only_after_time_and_frame_confirmation(pattern, command):
    recognizer = new_recognizer(minimum_frames=4, activation_seconds=0.36)
    arm(recognizer)
    if command == "LOCK_SCREEN":
        times = [0.40, 0.55, 0.70, 0.85, 1.00, 1.15, 1.30, 1.45]
    elif command == "TASK_VIEW":
        times = [0.40, 0.52, 0.64, 0.76, 0.88, 1.00]
    else:
        times = [0.40, 0.52, 0.64, 0.78]
    assert feed(recognizer, pattern, times) == command
    assert not recognizer.armed
    assert feed(recognizer, pattern, [0.90, 1.05, 1.20, 1.35]) is None


def test_lock_screen_requires_longer_hold_than_other_shortcuts():
    recognizer = new_recognizer(lock_screen_seconds=1.0, lock_screen_minimum_frames=8)
    arm(recognizer)
    lock = COMMAND_TO_POSE["LOCK_SCREEN"]
    assert feed(recognizer, lock, [0.40, 0.55, 0.70, 0.85, 1.00, 1.15, 1.30]) is None
    assert recognizer.armed
    assert feed(recognizer, lock, [1.45]) == "LOCK_SCREEN"


def test_neutral_must_be_held_before_startup_arming():
    recognizer = new_recognizer()
    assert feed(recognizer, NEUTRAL_POSE, [0.0, 0.10]) is None
    assert not recognizer.armed
    assert feed(recognizer, NEUTRAL_POSE, [0.20, 0.30]) is None
    assert recognizer.armed


def test_rearm_requires_full_neutral_hold_after_a_command():
    recognizer = new_recognizer()
    arm(recognizer)
    pattern = COMMAND_TO_POSE["MINIMIZE_ACTIVE"]
    assert feed(recognizer, pattern, [0.40, 0.52, 0.64, 0.78]) == "MINIMIZE_ACTIVE"
    feed(recognizer, NEUTRAL_POSE, [0.90, 1.04])
    assert not recognizer.armed
    assert feed(recognizer, pattern, [1.16, 1.30, 1.44, 1.58]) is None
    feed(recognizer, NEUTRAL_POSE, [1.70, 1.84, 1.98])
    assert recognizer.armed


def test_uncertain_finger_observation_never_executes_a_shortcut():
    class UncertainDetector(FakeDetector):
        def observe(self, hand):
            states = list(hand.pose)
            states[2] = None
            return FingerObservation(tuple(states), (1.0, 1.0, 0.0, 1.0, 1.0))

    recognizer = ShortcutRecognizer(UncertainDetector())
    # A detector uncertainty cannot arm the neutral gesture.
    feed(recognizer, NEUTRAL_POSE, [0.0, 0.14, 0.28, 0.42])
    assert not recognizer.armed
    assert recognizer.process(SimpleNamespace(pose=COMMAND_TO_POSE["TASK_VIEW"]), now=0.60) is None


def test_large_frame_gap_restarts_candidate_timer():
    recognizer = new_recognizer()
    arm(recognizer)
    pattern = COMMAND_TO_POSE["FILE_EXPLORER"]
    assert feed(recognizer, pattern, [0.40, 0.52, 0.64]) is None
    assert feed(recognizer, pattern, [1.30, 1.42, 1.54]) is None
    assert recognizer.armed
    assert feed(recognizer, pattern, [1.66, 1.78]) == "FILE_EXPLORER"


def test_tracking_reset_disarms_and_resets_detector():
    detector = FakeDetector()
    recognizer = ShortcutRecognizer(detector)
    arm(recognizer)
    recognizer.reset()
    assert not recognizer.armed
    assert detector.reset_count == 1
    assert recognizer.process(SimpleNamespace(pose=COMMAND_TO_POSE["TASK_VIEW"]), now=1.0) is None


def test_shortcut_commands_use_correct_windows_key_chords():
    expected = {
        "TASK_VIEW": (0x5B, 0x09),
        "MINIMIZE_ACTIVE": (0x5B, 0x28),
        "MAXIMIZE_ACTIVE": (0x5B, 0x26),
        "FILE_EXPLORER": (0x5B, 0x45),
        "SNIPPING_TOOL": (0x5B, 0x10, 0x53),
        "LOCK_SCREEN": (0x5B, 0x4C),
    }
    assert SHORTCUT_KEYS == expected


def test_controller_whitelists_only_six_commands():
    sender = RecordingSender()
    controller = ShortcutController(sender=sender)
    for command, chord in SHORTCUT_KEYS.items():
        controller.execute(command)
        assert sender.calls[-1] == chord
    with pytest.raises(ValueError):
        controller.execute("RUN_ARBITRARY_COMMAND")
    assert len(sender.calls) == 6


def test_sendinput_emits_key_down_then_reverse_key_up():
    fake = FakeUser32()
    WindowsShortcutSender(user32=fake).send((0x5B, 0x45))
    count, _size, events = fake.calls[0]
    assert count == 4
    assert [e[0] for e in events] == [INPUT_KEYBOARD] * 4
    assert [e[1] for e in events] == [0x5B, 0x45, 0x45, 0x5B]
    assert [e[2] for e in events] == [0, 0, KEYEVENTF_KEYUP, KEYEVENTF_KEYUP]


@pytest.mark.parametrize("keys", [(), (0,), (0xFF,), (-1,), (0x5B, 0x5B)])
def test_invalid_key_chords_send_nothing(keys):
    fake = FakeUser32()
    with pytest.raises(ValueError):
        WindowsShortcutSender(user32=fake).send(keys)
    assert fake.calls == []


def test_partial_sendinput_reports_failed_cleanup_as_possible_stuck_key():
    fake = FakeUser32(inserted=1, cleanup_inserted=0)
    with pytest.raises(OSError, match="may remain down"):
        WindowsShortcutSender(user32=fake).send((0x5B, 0x45))
    assert len(fake.calls) == 2
