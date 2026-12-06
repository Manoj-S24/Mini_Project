from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from hand_routing import select_handed_hand
from shortcut_controller import (
    SHORTCUT_KEYS,
    ShortcutController,
    WindowsShortcutSender,
    INPUT_KEYBOARD,
    KEYEVENTF_KEYUP,
    _INPUT,
)
from gesture_recognizer import GestureRecognizer
from shortcut_recognizer import (
    NEUTRAL_POSE,
    POSE_TO_COMMAND,
    ShortcutRecognizer,
)


@dataclass
class FingerStates:
    thumb: bool
    index: bool
    middle: bool
    ring: bool
    pinky: bool


def synthetic_hand(pose):
    """Build simple landmarks whose five classifier angles match `pose`."""
    points = [[0.50, 0.50, 0.0] for _ in range(21)]
    triples = (
        (2, 3, 4, 0.20),
        (5, 6, 8, 0.35),
        (9, 10, 12, 0.47),
        (13, 14, 16, 0.61),
        (17, 18, 20, 0.76),
    )
    for extended, (a, b, c, x) in zip(pose, triples):
        points[a] = [x, 0.75, 0.0]
        points[b] = [x, 0.65, 0.0]
        points[c] = [x, 0.55, 0.0] if extended else [x + 0.08, 0.65, 0.0]
    return SimpleNamespace(landmarks=tuple(tuple(point) for point in points))


class FakeFingerDetector:
    def __init__(self):
        self.reset_count = 0
        self.frame_size = None

    def detect_fingers(self, hand):
        return FingerStates(*hand.pose)

    def reset(self):
        self.reset_count += 1

    def set_frame_size(self, width, height):
        self.frame_size = (width, height)


class RecordingSender:
    def __init__(self):
        self.calls = []

    def send(self, keys):
        self.calls.append(tuple(keys))


class FakeUser32:
    def __init__(self, inserted=None):
        self.calls = []
        self.inserted = inserted

    def SendInput(self, count, events, size):
        captured = []
        for index in range(count):
            captured.append((events[index].type, events[index].ki.wVk, events[index].ki.dwFlags))
        self.calls.append((count, size, captured))
        return count if self.inserted is None else self.inserted


class HandRoutingTests(unittest.TestCase):
    def make_hand(self, label, score):
        return SimpleNamespace(handedness=label, score=score)

    def test_order_does_not_change_left_right_routing(self):
        left = self.make_hand("Left", 0.91)
        right = self.make_hand("Right", 0.88)
        for ordering in ((left, right), (right, left)):
            self.assertIs(select_handed_hand(ordering, "Left", 0.60), left)
            self.assertIs(select_handed_hand(ordering, "Right", 0.0), right)

    def test_low_confidence_left_hand_is_rejected(self):
        left = self.make_hand("Left", 0.59)
        self.assertIsNone(select_handed_hand([left], "Left", 0.60))

    def test_non_finite_handedness_score_is_rejected(self):
        left = self.make_hand("Left", float("nan"))
        self.assertIsNone(select_handed_hand([left], "Left", 0.0))

    def test_duplicate_labels_are_ambiguous_and_fail_closed(self):
        left_a = self.make_hand("Left", 0.95)
        left_b = self.make_hand("Left", 0.70)
        self.assertIsNone(select_handed_hand([left_a, left_b], "Left", 0.60))

    def test_unknown_labels_are_not_routed(self):
        unknown = self.make_hand("Unknown", 0.99)
        self.assertIsNone(select_handed_hand([unknown], "Left", 0.0))
        self.assertIsNone(select_handed_hand([unknown], "Right", 0.0))


class ShortcutRecognitionTests(unittest.TestCase):
    def setUp(self):
        self.detector = FakeFingerDetector()
        self.recognizer = ShortcutRecognizer(
            self.detector, activation_frames=5, neutral_frames=3
        )

    @staticmethod
    def hand(pose):
        return SimpleNamespace(pose=pose)

    def feed(self, pose, frames=1):
        result = None
        for _ in range(frames):
            result = self.recognizer.process(self.hand(pose)) or result
        return result

    def test_exactly_six_unique_shortcut_poses(self):
        self.assertEqual(len(POSE_TO_COMMAND), 6)
        self.assertEqual(len(set(POSE_TO_COMMAND.values())), 6)

    def test_shortcut_poses_do_not_match_existing_right_move_or_scroll(self):
        for pose in POSE_TO_COMMAND:
            _thumb, index, middle, ring, pinky = pose
            right_move = index and not middle and not ring and not pinky
            right_scroll = index and middle and not ring and not pinky
            self.assertFalse(right_move, pose)
            self.assertFalse(right_scroll, pose)

    def test_real_angle_detector_recognizes_all_six_patterns_and_right_poses(self):
        for pose, command in POSE_TO_COMMAND.items():
            recognizer = ShortcutRecognizer(activation_frames=5, neutral_frames=3)
            neutral = synthetic_hand(NEUTRAL_POSE)
            target = synthetic_hand(pose)
            for _ in range(3):
                self.assertIsNone(recognizer.process(neutral))
            result = None
            for _ in range(5):
                result = recognizer.process(target) or result
            self.assertEqual(result, command, pose)

            right_recognizer = GestureRecognizer()
            self.assertEqual(right_recognizer.classify_gesture(target), "NONE", pose)

        right_move = GestureRecognizer()
        self.assertEqual(right_move.classify_gesture(synthetic_hand((False, True, False, False, False))), "MOVE")
        right_scroll = GestureRecognizer()
        self.assertEqual(right_scroll.classify_gesture(synthetic_hand((False, True, True, False, False))), "SCROLL_MODE")

    def test_neutral_pose_required_before_shortcut(self):
        command_pose = next(iter(POSE_TO_COMMAND))
        self.assertIsNone(self.feed(command_pose, 10))
        self.assertFalse(self.recognizer.armed)
        self.assertIsNone(self.feed(NEUTRAL_POSE, 3))
        self.assertTrue(self.recognizer.armed)
        self.assertEqual(self.feed(command_pose, 5), POSE_TO_COMMAND[command_pose])

    def test_held_pose_fires_once_until_neutral_rearms(self):
        command_pose = next(iter(POSE_TO_COMMAND))
        self.feed(NEUTRAL_POSE, 3)
        command = self.feed(command_pose, 5)
        self.assertEqual(command, POSE_TO_COMMAND[command_pose])
        self.assertIsNone(self.feed(command_pose, 30))
        self.assertFalse(self.recognizer.armed)
        self.feed(NEUTRAL_POSE, 3)
        self.assertTrue(self.recognizer.armed)
        self.assertEqual(self.feed(command_pose, 5), POSE_TO_COMMAND[command_pose])

    def test_tracking_reset_disarms_and_requires_new_neutral(self):
        command_pose = next(iter(POSE_TO_COMMAND))
        self.feed(NEUTRAL_POSE, 3)
        self.assertTrue(self.recognizer.armed)
        self.recognizer.reset()
        self.assertFalse(self.recognizer.armed)
        self.assertIsNone(self.feed(command_pose, 10))
        self.assertEqual(self.detector.reset_count, 1)

    def test_shortcut_activation_needs_consecutive_matching_frames(self):
        command_pose = next(iter(POSE_TO_COMMAND))
        self.feed(NEUTRAL_POSE, 3)
        self.assertIsNone(self.feed(command_pose, 4))
        self.assertEqual(self.feed(command_pose, 1), POSE_TO_COMMAND[command_pose])


class ShortcutSendingTests(unittest.TestCase):
    def test_whitelist_maps_to_expected_virtual_key_chords(self):
        self.assertEqual(SHORTCUT_KEYS["TASK_VIEW"], (0x5B, 0x09))
        self.assertEqual(SHORTCUT_KEYS["FILE_EXPLORER"], (0x5B, 0x45))
        self.assertEqual(SHORTCUT_KEYS["SETTINGS"], (0x5B, 0x49))
        self.assertEqual(SHORTCUT_KEYS["TASK_MANAGER"], (0x11, 0x10, 0x1B))
        self.assertEqual(SHORTCUT_KEYS["SNIPPING_TOOL"], (0x5B, 0x10, 0x53))
        self.assertEqual(SHORTCUT_KEYS["SHOW_DESKTOP"], (0x5B, 0x44))

    def test_controller_sends_only_whitelisted_commands(self):
        sender = RecordingSender()
        controller = ShortcutController(sender=sender)
        controller.execute("FILE_EXPLORER")
        self.assertEqual(sender.calls, [SHORTCUT_KEYS["FILE_EXPLORER"]])
        with self.assertRaises(ValueError):
            controller.execute("ARBITRARY_COMMAND")
        self.assertEqual(len(sender.calls), 1)

    def test_sendinput_emits_keydown_then_reverse_keyup(self):
        fake = FakeUser32()
        sender = WindowsShortcutSender(user32=fake)
        sender.send((0x11, 0x10, 0x1B))
        count, size, events = fake.calls[0]
        self.assertEqual(count, 6)
        self.assertEqual(size, __import__("ctypes").sizeof(_INPUT))
        self.assertEqual([event[0] for event in events], [INPUT_KEYBOARD] * 6)
        self.assertEqual([event[1] for event in events], [0x11, 0x10, 0x1B, 0x1B, 0x10, 0x11])
        self.assertEqual([event[2] for event in events], [0, 0, 0, KEYEVENTF_KEYUP, KEYEVENTF_KEYUP, KEYEVENTF_KEYUP])

    def test_partial_sendinput_attempts_key_release_and_raises(self):
        fake = FakeUser32(inserted=1)
        sender = WindowsShortcutSender(user32=fake)
        with self.assertRaises(OSError):
            sender.send((0x5B, 0x45))
        self.assertEqual(len(fake.calls), 2)
        cleanup = fake.calls[1][2]
        self.assertEqual([event[1] for event in cleanup], [0x45, 0x5B])
        self.assertTrue(all(event[2] == KEYEVENTF_KEYUP for event in cleanup))


if __name__ == "__main__":
    unittest.main()
