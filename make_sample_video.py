#!/usr/bin/env python3
"""Generate a synthetic test clip: moving shapes over a textured background.

Useful for trying the tracker without a webcam or a real video handy.

    python make_sample_video.py sample.mp4
"""

import sys

import cv2
import numpy as np

WIDTH, HEIGHT, FPS, SECONDS = 640, 480, 30, 12


def main(path: str = "sample.mp4") -> int:
    rng = np.random.default_rng(7)

    # Static textured background: uniform noise would make MOG2's job too easy.
    background = np.full((HEIGHT, WIDTH, 3), 60, dtype=np.uint8)
    for _ in range(120):
        x, y = rng.integers(0, WIDTH), rng.integers(0, HEIGHT)
        shade = int(rng.integers(35, 95))
        cv2.circle(background, (int(x), int(y)), int(rng.integers(6, 26)), (shade,) * 3, -1)
    background = cv2.GaussianBlur(background, (7, 7), 0)

    movers = [
        # (start, velocity, radius, color, first_frame, last_frame)
        ((-40, 150), (5.0, 0.6), 22, (60, 220, 255), 0, FPS * SECONDS),
        ((680, 300), (-4.2, -0.9), 18, (90, 255, 120), 0, FPS * SECONDS),
        ((320, -40), (0.8, 3.6), 15, (255, 140, 90), FPS * 2, FPS * 9),
        ((100, 440), (3.0, -2.4), 26, (200, 120, 255), FPS * 4, FPS * SECONDS),
    ]

    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        print(f"error: could not open writer for {path}", file=sys.stderr)
        return 1

    for frame_index in range(FPS * SECONDS):
        frame = background.copy()
        for (sx, sy), (vx, vy), radius, color, start, end in movers:
            if not start <= frame_index <= end:
                continue
            step = frame_index - start
            x = int(sx + vx * step)
            y = int(sy + vy * step + 12 * np.sin(step / 9.0))
            cv2.circle(frame, (x, y), radius, color, -1)
            cv2.circle(frame, (x, y), radius, (255, 255, 255), 1)
        frame = cv2.add(frame, rng.integers(0, 9, frame.shape, dtype=np.uint8))
        writer.write(frame)

    writer.release()
    print(f"wrote {path} ({WIDTH}x{HEIGHT}, {FPS} fps, {SECONDS}s, {len(movers)} objects)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "sample.mp4"))
