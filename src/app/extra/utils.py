import argparse
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.extra.config import PROJECT_ROOT, TAXONOMY


# Input
def parse_args() -> argparse.Namespace:
    """
    Argument parser for collecting optional video and model weight parameters from user at runtime.
    """
    parser = argparse.ArgumentParser(
        description="Run object detection + tracking + reporting on a video source."
    )

    parser.add_argument(
        "--video",
        "-v",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--weights",
        "-w",
        type=str,
        default=None,
    )

    return parser.parse_args()


# Video feed
class VideoStream:
    """
    Wrapper class around cv2 video capture lifecycle.
    """

    def __init__(self, source: Path) -> None:
        self.source = source
        self.cap = cv2.VideoCapture(str(self.source))

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        # Call the frame reader
        # ret = bool flag indicating successful frame read
        # frame = actual frame content as a np.ndarray

        ret, frame = self.cap.read()

        if not ret:
            return False, None
        return True, frame

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


# Detection
def get_taxonomy_label(label: str) -> str:
    """
    Situate a label within a predefined taxonomy.
    """
    for parent, children in TAXONOMY.items():
        if label in children:
            return parent
    return "other"


def save_frame(frame, frame_idx: int) -> None:
    out_dir = PROJECT_ROOT / "frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"frame_{frame_idx:06d}.png"
    cv2.imwrite(str(out_path), frame)


# Overlay
def color_from_conf(conf: float) -> tuple[int, int, int]:
    """
    Map confidence to BGR color:
      high   -> green
      medium -> yellow
      low    -> red
    """
    if conf >= 0.7:
        return (0, 255, 0)  # green
    elif conf >= 0.4:
        return (0, 255, 255)  # yellow
    else:
        return (0, 0, 255)  # red
