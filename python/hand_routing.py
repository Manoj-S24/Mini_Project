"""Fail-closed routing of MediaPipe hands by their handedness labels."""

from __future__ import annotations

import math


def select_handed_hand(hands, handedness: str, min_score: float = 0.0):
    """Return exactly one valid hand with the requested label, else None.

    A duplicated label is treated as ambiguous rather than choosing whichever
    hand happens to have the higher score. This prevents a left hand from being
    silently substituted for the right-hand pointer (or vice versa).

    The caller is expected to have discarded malformed landmarks first.
    """
    if handedness not in ("Left", "Right"):
        raise ValueError("handedness must be 'Left' or 'Right'")
    if not 0.0 <= min_score <= 1.0:
        raise ValueError("min_score must be between 0 and 1")

    matches = [hand for hand in hands if getattr(hand, "handedness", None) == handedness]
    if len(matches) != 1:
        return None

    hand = matches[0]
    try:
        score = float(hand.score)
    except (AttributeError, TypeError, ValueError):
        return None
    if not math.isfinite(score) or score < min_score:
        return None
    return hand
