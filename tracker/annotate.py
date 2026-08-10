"""Drawing helpers for the annotated output video."""

from __future__ import annotations

import cv2
import numpy as np

from .tracking import Track

FONT = cv2.FONT_HERSHEY_SIMPLEX


def color_for(track_id: int) -> tuple[int, int, int]:
    """Stable, well-separated BGR color per track ID.

    Golden-ratio hue stepping so consecutive IDs never look alike.
    """
    hue = int((track_id * 137.508) % 180)
    hsv = np.uint8([[[hue, 200, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


def _label_box(
    frame: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]
) -> None:
    """Filled caption anchored above (x, y), nudged inside the frame edges."""
    scale, thickness = 0.5, 1
    (tw, th), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    top = max(0, y - th - baseline - 4)
    left = min(max(0, x), frame.shape[1] - tw - 6)
    cv2.rectangle(
        frame, (left, top), (left + tw + 6, top + th + baseline + 4), color, cv2.FILLED
    )
    cv2.putText(
        frame,
        text,
        (left + 3, top + th + 2),
        FONT,
        scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )


def draw_tracks(
    frame: np.ndarray,
    tracks: list[Track],
    trail_length: int = 64,
    show_score: bool = True,
) -> np.ndarray:
    """Draw boxes, IDs and centroid trails onto a copy of `frame`."""
    canvas = frame.copy()
    for track in tracks:
        color = color_for(track.track_id)
        x1, y1, x2, y2 = track.box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        caption = f"#{track.track_id} {track.label}"
        if show_score:
            caption += f" {track.score:.2f}"
        _label_box(canvas, caption, x1, y1, color)

        # Trail fades and thins toward the oldest point.
        points = track.path()[-trail_length:]
        for i in range(1, len(points)):
            fade = i / len(points)
            faded = tuple(int(c * (0.35 + 0.65 * fade)) for c in color)
            cv2.line(canvas, points[i - 1], points[i], faded, max(1, int(1 + 2 * fade)))
        if points:
            cv2.circle(canvas, points[-1], 3, color, cv2.FILLED)
    return canvas


def draw_hud(
    frame: np.ndarray,
    frame_index: int,
    total_frames: int | None,
    active: int,
    total_ids: int,
    fps: float,
    backend: str,
) -> np.ndarray:
    """Translucent stats strip across the top of the frame."""
    height, width = frame.shape[:2]
    bar_height = 30
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, bar_height), (0, 0, 0), cv2.FILLED)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    counter = f"{frame_index}" if total_frames is None else f"{frame_index}/{total_frames}"
    text = (
        f"{backend} | frame {counter} | active {active} "
        f"| ids {total_ids} | {fps:.1f} fps"
    )
    cv2.putText(
        frame, text, (10, 20), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA
    )
    return frame


def mask_preview(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    """Foreground mask rendered as a BGR frame of the given size."""
    resized = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
