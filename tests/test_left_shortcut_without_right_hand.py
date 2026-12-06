"""Regression test: the left shortcut path remains active without a right hand.

Place this test beside the existing test_main_dual_hand_routing.py. That module
loads the real main.run_loop() with stubbed camera/OS collaborators.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = PROJECT_ROOT / "python"
TESTS_DIR = PROJECT_ROOT / "tests"
for directory in (PYTHON_DIR, TESTS_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from test_main_dual_hand_routing import MainDualHandRoutingTests, _Hand


def test_left_shortcut_runs_when_no_right_hand_is_detected():
    left = _Hand("Left")
    right_recognizer, right_controller, left_recognizer, left_controller = (
        MainDualHandRoutingTests()._run_one_frame([left])
    )

    # No right-hand input reaches the pointer recognizer/controller update.
    assert right_recognizer.processed == []
    assert right_controller.updated == []
    assert right_controller.no_hand_calls == 1

    # The detected left hand still reaches its independent shortcut path.
    assert left_recognizer.processed == [left]
    assert left_controller.commands == ["FILE_EXPLORER"]
