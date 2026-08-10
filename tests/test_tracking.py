"""Tracker unit tests. Run with: python -m pytest tests/ -q"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracker.detectors import Detection  # noqa: E402
from tracker.tracking import MultiObjectTracker, iou  # noqa: E402


def det(x, y, size=40, label="motion", score=0.9) -> Detection:
    """Detection with its top-left at (x, y)."""
    return Detection(box=(x, y, x + size, y + size), score=score, label=label)


def test_iou_identical_and_disjoint():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (50, 50, 60, 60)) == 0.0


def test_iou_half_overlap():
    # Two 10x20 boxes sharing a 10x10 region: 100 / (200 + 200 - 100).
    assert iou((0, 0, 10, 20), (0, 10, 10, 30)) == 100 / 300


def test_single_object_keeps_one_id():
    tracker = MultiObjectTracker(min_hits=2)
    for frame in range(20):
        tracker.update([det(10 + 5 * frame, 50)], frame, frame / 30)
    tracks = tracker.all_tracks()
    assert len(tracks) == 1
    assert tracks[0].hits == 20


def test_two_objects_get_distinct_ids():
    tracker = MultiObjectTracker(min_hits=2)
    for frame in range(15):
        tracker.update([det(10 + 4 * frame, 50), det(400, 50 + 4 * frame)], frame, frame / 30)
    assert {t.track_id for t in tracker.all_tracks()} == {1, 2}


def test_crossing_objects_do_not_swap_ids():
    """Velocity prediction should carry IDs through a crossing."""
    tracker = MultiObjectTracker(min_hits=2, max_distance=60)
    for frame in range(30):
        tracker.update([det(20 + 8 * frame, 100), det(260 - 8 * frame, 100)], frame, frame / 30)

    tracks = {t.track_id: t for t in tracker.all_tracks()}
    assert len(tracks) == 2
    # The one that started on the left must have ended on the right.
    left_start = min(tracks.values(), key=lambda t: t.history[0].cx)
    assert left_start.history[-1].cx > left_start.history[0].cx


def test_short_blob_never_confirmed():
    tracker = MultiObjectTracker(min_hits=4, max_age=2)
    for frame in range(2):
        tracker.update([det(10, 10)], frame, frame / 30)
    for frame in range(2, 12):
        tracker.update([], frame, frame / 30)
    assert tracker.all_tracks() == []


def test_track_survives_gap_within_max_age():
    tracker = MultiObjectTracker(min_hits=2, max_age=10)
    for frame in range(6):
        tracker.update([det(10 + 5 * frame, 50)], frame, frame / 30)
    for frame in range(6, 11):  # occluded
        tracker.update([], frame, frame / 30)
    for frame in range(11, 16):
        tracker.update([det(10 + 5 * frame, 50)], frame, frame / 30)

    tracks = tracker.all_tracks()
    assert len(tracks) == 1, "gap shorter than max_age should not split the track"


def test_track_dies_after_max_age():
    tracker = MultiObjectTracker(min_hits=2, max_age=3)
    for frame in range(6):
        tracker.update([det(10, 50)], frame, frame / 30)
    for frame in range(6, 15):
        tracker.update([], frame, frame / 30)
    for frame in range(15, 21):
        tracker.update([det(10, 50)], frame, frame / 30)

    assert len(tracker.all_tracks()) == 2, "gap beyond max_age should start a new ID"


def test_labels_are_not_mixed_when_matching_enabled():
    tracker = MultiObjectTracker(min_hits=1, match_labels=True)
    tracker.update([det(100, 100, label="person")], 0, 0.0)
    tracker.update([det(102, 100, label="car")], 1, 0.03)

    tracks = tracker.all_tracks()
    assert len(tracks) == 2
    assert {t.label for t in tracks} == {"person", "car"}


def test_distance_travelled_matches_straight_line():
    tracker = MultiObjectTracker(min_hits=1)
    for frame in range(11):
        tracker.update([det(0, 10 * frame)], frame, frame / 30)
    track = tracker.all_tracks()[0]
    assert abs(track.distance_travelled() - 100.0) < 1e-6


def test_ids_are_never_reused():
    tracker = MultiObjectTracker(min_hits=1, max_age=1)
    tracker.update([det(0, 0)], 0, 0.0)
    tracker.update([], 1, 0.03)
    tracker.update([], 2, 0.06)
    tracker.update([det(0, 0)], 3, 0.1)
    assert {t.track_id for t in tracker.all_tracks()} == {1, 2}
