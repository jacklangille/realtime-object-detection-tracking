from pathlib import Path
from typing import List, Optional

import numpy as np
from ultralytics import YOLO

from app.data_models.entities import Detection
from app.extra.config import ALLOWED_LABELS, MIN_CONFIDENCE_DEFAULT


class Detector:
    """
    Wrapper class around Ultralytics YOLO object detection model.
    """

    def __init__(
        self,
        weights_path: Path,
    ) -> None:
        self.weights_path = weights_path
        self.model = YOLO(str(self.weights_path))
        self.class_names = self.model.names
        self.min_confidence = MIN_CONFIDENCE_DEFAULT

    def detect(
        self,
        frame: np.ndarray,
        frame_index: Optional[int] = None,
    ) -> List["Detection"]:
        # Perform detection on this frame with the model
        boxes = self.model(frame)[0].boxes
        detections: List[Detection] = []

        # If no detections, immediately return empty list
        if boxes is None or len(boxes) == 0:
            return detections

        # If detections, iterate through each
        for box in boxes:
            # Get detection confidence (conf = objectness * class prob.)
            conf = float(box.conf[0].item())

            # Filter out low confidence detections
            if conf < self.min_confidence:
                continue

            # Get class id and label
            cls_id = int(box.cls[0].item())
            label = self.class_names.get(cls_id, str(cls_id))

            # Filter out objects we arent interested in
            if label not in ALLOWED_LABELS:
                continue

            # Get bbox coords
            xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
            x1, y1, x2, y2 = map(int, xyxy)

            # Update the state of the per frame list of detections using our custom Detection type
            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=conf,
                    class_id=cls_id,
                    label=label,
                    frame_index=frame_index,
                )
            )

        return detections
