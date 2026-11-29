"""Extra hand_tracker tests: lifecycle, validation, model lookup."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

import hand_tracker  # noqa: E402
from hand_tracker import HandTracker, map_to_screen  # noqa: E402


class FakeLandmarker:
    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1

    def detect_for_video(self, image, timestamp_ms):
        raise AssertionError("must not be reached")


def bare_tracker():
    instance = object.__new__(HandTracker)           # skips __init__ on purpose
    instance._landmarker = FakeLandmarker()
    instance._mirrored = False
    return instance


def test_close_is_idempotent_and_blocks_further_use():
    tracker = bare_tracker()
    tracker.close()
    tracker.close()
    assert tracker._landmarker.closed == 1
    with pytest.raises(RuntimeError, match="closed"):
        tracker.process(np.zeros((8, 8, 3), dtype=np.uint8))


def test_bad_frames_are_reported_as_bad_input():
    tracker = bare_tracker()
    with pytest.raises(ValueError, match="non-empty"):
        tracker.process(None)
    with pytest.raises(ValueError, match="uint8"):
        tracker.process(np.zeros((8, 8, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="grayscale, BGR or BGRA"):
        tracker.process(np.zeros((8, 8, 5), dtype=np.uint8))
    with pytest.raises(ValueError, match="grayscale, BGR or BGRA"):
        tracker.process(np.zeros((2, 8, 8, 3), dtype=np.uint8))


def test_constructor_arguments_are_validated_before_any_file_work():
    with pytest.raises(ValueError, match="max_hands"):
        HandTracker(max_hands=0)
    with pytest.raises(ValueError, match="min_tracking_confidence"):
        HandTracker(min_tracking_confidence=1.5)


def test_explicit_missing_model_does_not_fall_back(tmp_path):
    missing = tmp_path / "x.task"
    with pytest.raises(FileNotFoundError) as info:
        hand_tracker._resolve_model_path(missing)
    assert "curl -L -o models/hand_landmarker.task" in str(info.value)
    assert "Also looked in" not in str(info.value)


def test_default_model_falls_back_to_alternate_folders(tmp_path, monkeypatch):
    default = tmp_path / "missing" / "hand_landmarker.task"
    alternate = tmp_path / "other" / "hand_landmarker.task"
    alternate.parent.mkdir()
    alternate.write_bytes(b"model")

    monkeypatch.setattr(hand_tracker, "MODEL_PATH", default)
    monkeypatch.setattr(hand_tracker, "_alternate_model_paths", lambda: [alternate])
    assert hand_tracker._resolve_model_path(default) == alternate

    alternate.unlink()
    with pytest.raises(FileNotFoundError, match="Also looked in"):
        hand_tracker._resolve_model_path(default)


def test_map_to_screen_validation():
    with pytest.raises(ValueError, match="finite"):
        map_to_screen(float("nan"), 0.5, 100, 100)
    with pytest.raises(ValueError, match="positive"):
        map_to_screen(0.5, 0.5, 0, 100)


def test_draw_rejects_empty_frame():
    with pytest.raises(ValueError, match="non-empty"):
        HandTracker.draw(np.zeros((0, 0, 3), dtype=np.uint8), [])
