"""Trajectory logging: per-frame CSV, per-track JSON summary, path plot."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .annotate import color_for
from .tracking import Track

CSV_COLUMNS = [
    "frame",
    "timestamp_s",
    "track_id",
    "label",
    "score",
    "x1",
    "y1",
    "x2",
    "y2",
    "cx",
    "cy",
    "width",
    "height",
]


class TrajectoryLog:
    """Streams one CSV row per (frame, track) observation.

    Rows are written as they happen so a long run can be inspected — or
    interrupted — without losing the data collected so far.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=CSV_COLUMNS)
        self._writer.writeheader()
        self.rows_written = 0

    def log(self, tracks: list[Track], frame_index: int, timestamp: float) -> None:
        for track in tracks:
            x1, y1, x2, y2 = track.box
            cx, cy = track.centroid
            self._writer.writerow(
                {
                    "frame": frame_index,
                    "timestamp_s": round(timestamp, 3),
                    "track_id": track.track_id,
                    "label": track.label,
                    "score": round(track.score, 4),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "cx": round(cx, 1),
                    "cy": round(cy, 1),
                    "width": x2 - x1,
                    "height": y2 - y1,
                }
            )
            self.rows_written += 1

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "TrajectoryLog":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def summarize(tracks: list[Track], fps: float) -> list[dict]:
    """One record per track: lifetime, motion, and the sampled path."""
    records = []
    for track in tracks:
        points = track.path()
        duration_frames = track.last_frame - track.first_frame + 1
        duration_s = duration_frames / fps if fps > 0 else 0.0
        distance = track.distance_travelled()
        records.append(
            {
                "track_id": track.track_id,
                "label": track.label,
                "first_frame": track.first_frame,
                "last_frame": track.last_frame,
                "frames_tracked": track.hits,
                "duration_s": round(duration_s, 2),
                "distance_px": round(distance, 1),
                "avg_speed_px_per_s": round(distance / duration_s, 1)
                if duration_s > 0
                else 0.0,
                "start_xy": list(points[0]) if points else None,
                "end_xy": list(points[-1]) if points else None,
                "path": points,
            }
        )
    return records


def write_summary(
    path: Path, tracks: list[Track], fps: float, meta: dict | None = None
) -> dict:
    """Write the JSON summary and return the payload."""
    records = summarize(tracks, fps)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "meta": meta or {},
        "track_count": len(records),
        "label_counts": _count_labels(records),
        "tracks": records,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _count_labels(records: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        counts[record["label"]] = counts.get(record["label"], 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def write_path_plot(
    path: Path, tracks: list[Track], width: int, height: int, min_points: int = 5
) -> int:
    """Render every trajectory onto one dark canvas. Returns tracks drawn.

    A single glance at this image tells you the dominant motion paths in the
    scene, which the per-frame CSV cannot.
    """
    canvas = np.full((height, width, 3), 18, dtype=np.uint8)
    drawn = 0
    for track in tracks:
        points = track.path()
        if len(points) < min_points:
            continue
        drawn += 1
        color = color_for(track.track_id)
        cv2.polylines(canvas, [np.array(points, dtype=np.int32)], False, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, points[0], 5, (255, 255, 255), 1, cv2.LINE_AA)  # start
        cv2.circle(canvas, points[-1], 4, color, cv2.FILLED)  # end
        cv2.putText(
            canvas,
            f"#{track.track_id}",
            (points[-1][0] + 6, points[-1][1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        canvas,
        f"{drawn} trajectories  (white ring = start)",
        (10, height - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)
    return drawn
