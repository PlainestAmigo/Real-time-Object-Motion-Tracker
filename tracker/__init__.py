"""Real-time object and motion tracker built on OpenCV."""

from .detectors import Detection, MotionDetector, YoloDetector
from .tracking import MultiObjectTracker, Track

__version__ = "1.0.0"
__all__ = [
    "Detection",
    "MotionDetector",
    "YoloDetector",
    "MultiObjectTracker",
    "Track",
]
