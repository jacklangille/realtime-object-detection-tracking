from dataclasses import dataclass
from typing import Optional, Tuple

BBox = Tuple[int, int, int, int]  # (x1, y1, x2, y2)


@dataclass
class Detection:
    """
    Data structure to represent detections.
    """

    bbox: BBox  # Bounding box of object
    confidence: float  # Confidence (objectness * probability of class)
    class_id: int  # COCO class ID
    label: str  # COCO class label
    frame_index: Optional[int] = None  # Frame number


@dataclass
class Track:
    """
    Data structure to represent tracks.
    """

    track_id: int  # integer id for the track
    label: str  # detection label
    bbox: BBox  # bounding box
    confidence: float  # confidence
    frame_index: int  # frame number

    vx: float = 0.0  # mean flow in x (pixels/frame)
    vy: float = 0.0  # mean flow in y (pixels/frame)
    speed: float = 0.0  # magnitude of velocity (pixels/frame)
    moving: bool = False  # is track considered moving?
    direction: str = "?"  # direction label - left/right/up/down

    age: int = 0  # age in frames
    hits: int = 0  # number of hits
    misses: int = 0  # number of misses

    def update_from_detection(self, detection: Detection, frame_index: int) -> None:
        """Update this track with a new detection match."""
        self.bbox = detection.bbox
        self.confidence = detection.confidence
        self.frame_index = frame_index

        self.hits += 1
        self.misses = 0
        self.age += 1

    def mark_missed(self) -> None:
        """Mark this track as missed for the current frame."""
        self.misses += 1
        self.age += 1
