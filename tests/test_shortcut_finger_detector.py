from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from shortcut_finger_detector import FingerObservation, ShortcutFingerDetector


def synthetic_hand(pattern):
    """Simple normalized 21-point hand fixture for rule-level geometry tests."""
    assert len(pattern) == 5
    points = [[0.52, 0.70, 0.0] for _ in range(21)]

    # Palm geometry: wrist, index MCP, middle MCP and pinky MCP.
    points[0] = [0.55, 0.85, 0.0]
    points[5] = [0.35, 0.55, 0.0]
    points[9] = [0.50, 0.50, 0.0]
    points[13] = [0.65, 0.53, 0.0]
    points[17] = [0.78, 0.58, 0.0]

    # Straight thumb points away from the palm; folded thumb lies close to index MCP.
    points[1] = [0.40, 0.50, 0.0]
    points[2] = [0.30, 0.45, 0.0]
    if pattern[0] == "1":
        points[3] = [0.14, 0.35, 0.0]
        points[4] = [0.03, 0.22, 0.0]      # spread ~1.07 palm widths, like a real open thumb
    else:
        points[3] = [0.33, 0.53, 0.0]
        points[4] = [0.37, 0.56, 0.0]

    # PIP angle is near straight for extended fingers and clearly flexed for folded.
    triples = (
        (5, 6, 8, 0.35, 0.55),
        (9, 10, 12, 0.50, 0.50),
        (13, 14, 16, 0.65, 0.53),
        (17, 18, 20, 0.78, 0.58),
    )
    for bit, (mcp, pip, tip, x, y) in zip(pattern[1:], triples):
        extended = bit == "1"
        points[mcp] = [x, y, 0.0]
        points[pip] = [x, y - 0.15, 0.0]
        points[tip] = [x, y - 0.30, 0.0] if extended else [x + 0.10, y - 0.10, 0.0]

    return SimpleNamespace(landmarks=tuple(tuple(point) for point in points))


@pytest.mark.parametrize("pattern", ["11111", "01111", "01000", "01100", "01110", "11000", "00000"])
def test_detector_recognizes_clear_reference_poses(pattern):
    detector = ShortcutFingerDetector()
    for _ in range(4):
        observation = detector.observe(synthetic_hand(pattern))
    assert isinstance(observation, FingerObservation)
    assert observation.pattern == pattern
    assert all(score > 0 for score in observation.confidence)


def test_detector_returns_uncertain_instead_of_guessing_borderline_finger():
    detector = ShortcutFingerDetector()
    hand = synthetic_hand("11111")
    points = [list(p) for p in hand.landmarks]
    # Move the index tip into a borderline pose: neither confidently extended nor folded.
    points[8] = [points[5][0] + 0.10, points[5][1] - 0.25, 0.0]
    observation = detector.observe(SimpleNamespace(landmarks=tuple(tuple(p) for p in points)))
    assert observation.pose is None
    assert observation.states[1] is None


def test_detector_resets_hysteresis():
    detector = ShortcutFingerDetector()
    detector.observe(synthetic_hand("11111"))
    assert detector._previous["index"] is True
    detector.reset()
    assert all(state is None for state in detector._previous.values())


def test_detector_rejects_malformed_landmarks():
    detector = ShortcutFingerDetector()
    with pytest.raises(ValueError, match="21 hand landmarks"):
        detector.observe(SimpleNamespace(landmarks=((0.0, 0.0, 0.0),) * 20))


def test_frame_size_must_be_positive():
    detector = ShortcutFingerDetector()
    with pytest.raises(ValueError):
        detector.set_frame_size(640, 0)
