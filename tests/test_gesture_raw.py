"""The diagnostics overlay shows the raw gesture before debounce (2d)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gesture_recognizer import GestureRecognizer  # noqa: E402
from test_pointer_controller import make_hand  # noqa: E402


def test_last_raw_gesture_is_visible_before_the_debounced_one_changes():
    recognizer = GestureRecognizer(debounce_frames=3)
    recognizer.set_frame_size(640, 480)
    recognizer.classify_gesture = lambda hand: "MOVE"     # raw classification
    hand = make_hand()

    for _ in range(2):
        assert recognizer.process(hand).gesture == "NONE"  # still debouncing
        assert recognizer.last_raw_gesture == "MOVE"

    assert recognizer.process(hand).gesture == "MOVE"
    assert recognizer.last_raw_gesture == "MOVE"

    recognizer.reset()
    assert recognizer.last_raw_gesture == "NONE"
