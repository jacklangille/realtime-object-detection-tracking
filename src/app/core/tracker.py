from typing import Dict, List, Tuple

import numpy as np

from app.core.detector import Detection
from app.data_models.entities import BBox, Track
from app.extra.config import IOU_DEFAULT


class Tracker:
    def __init__(
        self,
        max_misses: int = 5,
    ) -> None:
        self.iou_threshold = IOU_DEFAULT
        self.max_misses = int(max_misses)

        self.next_id: int = 1
        self.tracks: Dict[int, Track] = {}
        self.dead_tracks: Dict[int, Track] = {}

    @staticmethod
    def _iou(b1: BBox, b2: BBox) -> float:
        # coords of overlap
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])

        # width/height of overlap
        w = max(0, x2 - x1)
        h = max(0, y2 - y1)
        # area of overlap
        inter = w * h
        if inter <= 0:
            return 0.0

        area1 = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1])
        area2 = max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1])

        # union of two areas
        denom = area1 + area2 - inter
        if denom <= 0:
            return 0.0

        return inter / denom

    def update(self, detections: List[Detection], frame_index: int) -> List[Track]:
        # if no active tracks and no detections, nothing to do
        if not self.tracks and not detections:
            return []

        active_items = list(self.tracks.items())  # list of (track_id, track)
        active_tracks = [t for _, t in active_items]  # list of track objects

        # Match current detections to existing tracks with IoU
        matches, unmatched_track_idxs, unmatched_det_idxs = (
            self._match_detections_to_tracks(active_tracks, detections)
        )

        # Update matched tracks
        for t_idx, d_idx in matches:
            track_id, track = active_items[t_idx]
            det = detections[d_idx]
            track.update_from_detection(det, frame_index)
            self.tracks[track_id] = track

        # Mark unmatched tracks as missed
        for t_idx in unmatched_track_idxs:
            track_id, track = active_items[t_idx]
            track.mark_missed()
            self.tracks[track_id] = track

        # Prune dead tracks
        self._prune_dead_tracks()

        # Start new tracks for unmatched detections
        for d_idx in unmatched_det_idxs:
            self._start_new_track(detections[d_idx], frame_index)

        return list(self.tracks.values())

    def _match_detections_to_tracks(
        self,
        tracks: List[Track],
        detections: List[Detection],
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        num_tracks = len(tracks)
        num_dets = len(detections)

        # If number of tracks or number of detections is empty, return empty list of matches
        if num_tracks == 0 or num_dets == 0:
            return [], list(range(num_tracks)), list(range(num_dets))

        iou_matrix = self._build_iou_matrix(tracks, detections)
        """
        IoU matrix:
        Rows = existing active tracks
        Columns = new detections
        Entry i,j is then IoU between track i and detection j
                 Det0   Det1   Det2   Det3
        Track0   0.82   0.03   0.00   0.10
        Track1   0.02   0.67   0.09   0.00
        Track2   0.00   0.01   0.55   0.02
        """
        matches = []
        unmatched_track_idxs = list(range(num_tracks))
        unmatched_det_idxs = list(range(num_dets))

        # Greedy IoU matching
        while iou_matrix.size:
            t_idx, d_idx = np.unravel_index(
                np.argmax(iou_matrix), iou_matrix.shape
            )  # indices of the (track, detection) pair with the highest iou

            max_iou = float(iou_matrix[t_idx, d_idx])  # Compute IoU

            # If the best remaining IoU is below threshold, stop:
            # all other IoUs are <= this one because we used argmax above.
            if max_iou < self.iou_threshold:
                break

            matches.append((t_idx, d_idx))  # Record this (track_idx, det_idx) match

            # Remove these indices from the unmatched lists since we've assigned this track and detection
            if t_idx in unmatched_track_idxs:
                unmatched_track_idxs.remove(t_idx)
            if d_idx in unmatched_det_idxs:
                unmatched_det_idxs.remove(d_idx)

            # Invalidate the rows/cols that we've used
            iou_matrix[t_idx, :] = -1.0
            iou_matrix[:, d_idx] = -1.0

        return matches, unmatched_track_idxs, unmatched_det_idxs

    def _build_iou_matrix(
        self,
        tracks: List[Track],
        detections: List[Detection],
    ) -> np.ndarray:
        num_tracks = len(tracks)
        num_dets = len(detections)

        iou_matrix = np.zeros((num_tracks, num_dets), dtype=float)

        # If no tracks or detections return 0 valued matrix
        if num_tracks == 0 or num_dets == 0:
            return iou_matrix

        # Iterate through tracks and detectiosn and construct matrix
        for i, track in enumerate(tracks):
            for j, det in enumerate(detections):
                iou_matrix[i, j] = self._iou(track.bbox, det.bbox)

        return iou_matrix

    def _start_new_track(self, detection: Detection, frame_index: int) -> Track:
        track_id = (
            self.next_id
        )  # update the current track id to be the previous next id
        self.next_id += 1  # increment the next id

        # create new track object
        track = Track(
            track_id=track_id,
            label=detection.label,
            bbox=detection.bbox,
            confidence=detection.confidence,
            frame_index=frame_index,
            age=1,
            hits=1,
            misses=0,
        )

        self.tracks[track_id] = track
        return track

    def _prune_dead_tracks(self) -> None:
        # Removes any tracks whose misses exceed max_misses
        to_remove = [
            track_id
            for track_id, track in self.tracks.items()
            if track.misses > self.max_misses
        ]

        for track_id in to_remove:
            self.dead_tracks[track_id] = self.tracks[track_id]
            del self.tracks[
                track_id
            ]  # Remove this track from our dict of active tracks
