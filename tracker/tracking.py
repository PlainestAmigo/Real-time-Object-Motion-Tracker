"""Multi-object tracker: turns per-frame detections into persistent IDs.

The approach is SORT-like but deliberately dependency-free. Each track carries a
constant-velocity estimate of its centroid, which is used to *predict* where the
box should be before matching. Matching is greedy on a combined IoU + centroid
distance score, which handles the case background subtraction produces a lot of:
boxes that jump in size frame to frame and so have poor raw IoU.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .detectors import Detection

Box = tuple[int, int, int, int]


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class TrackPoint:
    """One observation of a track."""

    frame: int
    timestamp: float
    box: Box
    cx: float
    cy: float
    score: float


@dataclass
class Track:
    track_id: int
    label: str
    box: Box
    score: float
    first_frame: int
    last_frame: int
    history: deque[TrackPoint] = field(default_factory=lambda: deque(maxlen=512))
    hits: int = 1
    age: int = 0  # frames since the last successful match
    velocity: tuple[float, float] = (0.0, 0.0)
    confirmed: bool = False

    @property
    def centroid(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def predicted_box(self) -> Box:
        """Box shifted by one step of the current velocity estimate."""
        vx, vy = self.velocity
        dx, dy = int(round(vx)), int(round(vy))
        x1, y1, x2, y2 = self.box
        return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)

    def path(self) -> list[tuple[int, int]]:
        """Centroid trail as integer pixel coordinates, oldest first."""
        return [(int(p.cx), int(p.cy)) for p in self.history]

    def distance_travelled(self) -> float:
        """Total path length in pixels."""
        pts = self.path()
        return sum(
            ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
            for a, b in zip(pts, pts[1:])
        )


class MultiObjectTracker:
    """Greedy IoU + distance tracker with track birth/death management.

    Args:
        iou_threshold: minimum IoU for a match to be considered at all.
        max_age: frames a track survives unmatched before it is dropped.
        min_hits: matches required before a track is drawn/logged as confirmed.
            Suppresses one-frame noise blobs.
        max_distance: fallback association radius in pixels, used when boxes
            do not overlap enough for IoU alone to decide.
        match_labels: require detection label == track label to match. Useful
            for YOLO, meaningless for motion (everything is "motion").
    """

    def __init__(
        self,
        iou_threshold: float = 0.2,
        max_age: int = 20,
        min_hits: int = 3,
        max_distance: float = 90.0,
        match_labels: bool = True,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.max_distance = max_distance
        self.match_labels = match_labels

        self.tracks: list[Track] = []
        self.finished: list[Track] = []
        self._next_id = 1

    def _affinity(self, track: Track, det: Detection) -> float:
        """Match score in [0, 1]; 0 means "not allowed to match"."""
        if self.match_labels and track.label != det.label:
            return 0.0

        predicted = track.predicted_box()
        overlap = max(iou(predicted, det.box), iou(track.box, det.box))

        px, py = ((predicted[0] + predicted[2]) / 2.0, (predicted[1] + predicted[3]) / 2.0)
        dx, dy = det.centroid
        dist = ((px - dx) ** 2 + (py - dy) ** 2) ** 0.5
        closeness = max(0.0, 1.0 - dist / self.max_distance)

        if overlap < self.iou_threshold and closeness <= 0.0:
            return 0.0
        return 0.7 * overlap + 0.3 * closeness

    def update(
        self, detections: list[Detection], frame_index: int, timestamp: float
    ) -> list[Track]:
        """Advance the tracker one frame. Returns the currently confirmed tracks."""
        for track in self.tracks:
            track.age += 1

        pairs = [
            (self._affinity(t, d), ti, di)
            for ti, t in enumerate(self.tracks)
            for di, d in enumerate(detections)
        ]
        pairs = [p for p in pairs if p[0] > 0.0]
        pairs.sort(key=lambda p: p[0], reverse=True)

        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        for _, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            used_tracks.add(ti)
            used_dets.add(di)
            self._apply_match(self.tracks[ti], detections[di], frame_index, timestamp)

        for di, det in enumerate(detections):
            if di not in used_dets:
                self._spawn(det, frame_index, timestamp)

        # Retire tracks that have gone unmatched too long.
        alive: list[Track] = []
        for track in self.tracks:
            if track.age > self.max_age:
                if track.confirmed:
                    self.finished.append(track)
            else:
                alive.append(track)
        self.tracks = alive

        return [t for t in self.tracks if t.confirmed and t.age == 0]

    def _apply_match(
        self, track: Track, det: Detection, frame_index: int, timestamp: float
    ) -> None:
        old_cx, old_cy = track.centroid
        new_cx, new_cy = det.centroid

        # Exponential smoothing keeps the velocity from whipping around on one
        # noisy box while still reacting within a few frames.
        elapsed = max(1, frame_index - track.last_frame)
        vx = (new_cx - old_cx) / elapsed
        vy = (new_cy - old_cy) / elapsed
        track.velocity = (
            0.6 * track.velocity[0] + 0.4 * vx,
            0.6 * track.velocity[1] + 0.4 * vy,
        )

        track.box = det.box
        track.score = det.score
        track.label = det.label
        track.last_frame = frame_index
        track.hits += 1
        track.age = 0
        if track.hits >= self.min_hits:
            track.confirmed = True
        track.history.append(
            TrackPoint(frame_index, timestamp, det.box, new_cx, new_cy, det.score)
        )

    def _spawn(self, det: Detection, frame_index: int, timestamp: float) -> None:
        cx, cy = det.centroid
        track = Track(
            track_id=self._next_id,
            label=det.label,
            box=det.box,
            score=det.score,
            first_frame=frame_index,
            last_frame=frame_index,
            confirmed=self.min_hits <= 1,
        )
        track.history.append(
            TrackPoint(frame_index, timestamp, det.box, cx, cy, det.score)
        )
        self.tracks.append(track)
        self._next_id += 1

    def all_tracks(self) -> list[Track]:
        """Every confirmed track seen so far, retired and still-live."""
        live = [t for t in self.tracks if t.confirmed]
        return sorted(self.finished + live, key=lambda t: t.track_id)
