"""Detection backends.

Every detector takes a BGR frame and returns a list of Detection objects.
Two are provided:

  MotionDetector  - MOG2 background subtraction + contour extraction. No model
                    download, works on any machine, but only sees things that
                    move relative to a mostly-static camera.
  YoloDetector    - ultralytics YOLO. Knows *what* it is looking at and works
                    on a moving camera, but needs the extra dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    """One detected object in one frame. Box is (x1, y1, x2, y2) in pixels."""

    box: tuple[int, int, int, int]
    score: float
    label: str = "object"

    @property
    def centroid(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.box
        return max(0, x2 - x1) * max(0, y2 - y1)


class MotionDetector:
    """Background subtraction detector.

    MOG2 builds a per-pixel model of the background over time; pixels that stop
    fitting that model are foreground. The raw mask is speckled, so we open it
    to kill single-pixel noise and dilate to merge the pieces of one object
    back into a single blob before contouring.
    """

    def __init__(
        self,
        min_area: int = 800,
        history: int = 500,
        var_threshold: float = 32.0,
        detect_shadows: bool = True,
        learning_rate: float = -1.0,
        warmup_frames: int = 15,
    ) -> None:
        self.min_area = min_area
        self.learning_rate = learning_rate
        self.warmup_frames = warmup_frames
        self._frames_seen = 0
        self._subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history,
            varThreshold=var_threshold,
            detectShadows=detect_shadows,
        )
        self._open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        self._frames_seen += 1
        mask = self._subtractor.apply(frame, learningRate=self.learning_rate)

        # MOG2 marks shadows as 127; anything below 200 is shadow or background.
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._open_kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._close_kernel, iterations=2)
        mask = cv2.dilate(mask, self._close_kernel, iterations=1)
        self.last_mask = mask

        # The model has not settled yet; early frames are almost all foreground.
        if self._frames_seen <= self.warmup_frames:
            return []

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            # Fill ratio doubles as a confidence: a solid blob is a real object,
            # a sparse one is usually leftover noise spanning a wide box.
            score = float(area) / float(max(1, w * h))
            detections.append(
                Detection(box=(x, y, x + w, y + h), score=round(score, 3), label="motion")
            )
        return detections


class YoloDetector:
    """Ultralytics YOLO detector. Requires `pip install ultralytics`."""

    def __init__(
        self,
        weights: str = "yolov8n.pt",
        conf: float = 0.35,
        iou: float = 0.5,
        classes: list[str] | None = None,
        device: str | None = None,
        imgsz: int = 640,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on install
            raise RuntimeError(
                "The yolo backend needs ultralytics. Install it with:\n"
                "    pip install ultralytics\n"
                "or run with --backend motion, which has no extra dependencies."
            ) from exc

        self.model = YOLO(weights)
        self.conf = conf
        self.iou = iou
        self.device = device
        self.imgsz = imgsz
        self.names: dict[int, str] = self.model.names

        self.class_filter: list[int] | None = None
        if classes:
            wanted = {c.strip().lower() for c in classes}
            self.class_filter = [i for i, n in self.names.items() if n.lower() in wanted]
            unknown = wanted - {self.names[i].lower() for i in self.class_filter}
            if unknown:
                raise ValueError(
                    f"Unknown class name(s): {sorted(unknown)}. "
                    f"Available: {sorted(self.names.values())}"
                )

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            frame,
            conf=self.conf,
            iou=self.iou,
            classes=self.class_filter,
            device=self.device,
            imgsz=self.imgsz,
            verbose=False,
        )
        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for xyxy, score, cls in zip(
                boxes.xyxy.cpu().numpy(),
                boxes.conf.cpu().numpy(),
                boxes.cls.cpu().numpy().astype(int),
            ):
                x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
                detections.append(
                    Detection(
                        box=(x1, y1, x2, y2),
                        score=float(score),
                        label=self.names.get(int(cls), str(cls)),
                    )
                )
        return detections


def build_detector(args) -> MotionDetector | YoloDetector:
    """Construct the detector described by parsed CLI args."""
    if args.backend == "motion":
        return MotionDetector(
            min_area=args.min_area,
            history=args.mog_history,
            var_threshold=args.mog_var_threshold,
        )
    return YoloDetector(
        weights=args.weights,
        conf=args.conf,
        classes=args.classes,
        device=args.device,
        imgsz=args.imgsz,
    )
