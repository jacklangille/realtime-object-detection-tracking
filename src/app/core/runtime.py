import time
from pathlib import Path
from typing import Dict

import cv2

from app.core.detector import Detector
from app.core.motion import update_track_motion
from app.core.tracker import Tracker
from app.extra.config import SNAPSHOT_FREQ, TARGET_H_PX, TARGET_W_PX, WINDOW_NAME
from app.extra.resource_monitor import ResourceMonitor
from app.extra.utils import VideoStream, color_from_conf, get_taxonomy_label, save_frame


class AppRuntime:
    """
    Main application runtime class.
    """

    def __init__(self, source: Path, weights_path: Path) -> None:
        self.stream = VideoStream(source)
        self.detector = Detector(weights_path)
        self.tracker = Tracker()
        self.monitor = ResourceMonitor()

        self.snapshot_every = SNAPSHOT_FREQ
        self.last_res: Dict | None = None

        self.frame_idx = 0
        self.prev_gray = None

        self._setup_window_and_trackbars()

    # GUI
    def _setup_window_and_trackbars(self) -> None:
        cv2.namedWindow(WINDOW_NAME)  # Create window

        # Create trackbars
        cv2.createTrackbar(
            "conf",
            WINDOW_NAME,
            int(self.detector.min_confidence * 100),
            100,
            lambda x: None,
        )
        cv2.createTrackbar(
            "iou",
            WINDOW_NAME,
            int(self.tracker.iou_threshold * 100),
            100,
            lambda x: None,
        )
        cv2.createTrackbar(
            "misses", WINDOW_NAME, self.tracker.max_misses, 50, lambda x: None
        )

    def _update_params_from_trackbars(self) -> None:
        conf_val = cv2.getTrackbarPos("conf", WINDOW_NAME) / 100.0
        iou_val = cv2.getTrackbarPos("iou", WINDOW_NAME) / 100.0
        misses_val = cv2.getTrackbarPos("misses", WINDOW_NAME)

        conf_val = max(0.0, min(1.0, conf_val))
        iou_val = max(0.0, min(1.0, iou_val))
        misses_val = max(0, misses_val)

        self.detector.min_confidence = conf_val
        self.tracker.iou_threshold = iou_val
        self.tracker.max_misses = misses_val

    def _draw_tracks(self, frame, tracks) -> None:
        for track in tracks:
            x1, y1, x2, y2 = track.bbox
            conf = track.confidence
            label = track.label
            tax_label = get_taxonomy_label(label)
            track_id = track.track_id

            color = color_from_conf(conf)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness=1)

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            arrow_scale = 3
            end_x = int(cx + track.vx * arrow_scale)
            end_y = int(cy + track.vy * arrow_scale)
            cv2.arrowedLine(
                frame,
                (cx, cy),
                (end_x, end_y),
                color,
                thickness=2,
                tipLength=0.3,
            )

            age = track.age
            misses = track.misses
            speed = track.speed
            direction = track.direction

            text = (
                f"ID{track_id} {tax_label}/{label} {conf:.2f} "
                f"a={age} m={misses} v={speed:.1f}px/f {direction}"
            )
            text_pos = (x1, y1 - 5 if y1 - 5 > 10 else y1 + 15)

            cv2.putText(
                frame,
                text,
                text_pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                thickness=2,
            )
            cv2.putText(
                frame,
                text,
                text_pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                thickness=2,
            )

    def _update_resource_monitor(self, frame_start: float) -> float:
        frame_latency = time.time() - frame_start
        self.monitor.update_frame(frame_latency)

        if self.frame_idx % self.snapshot_every == 0:
            self.last_res = self.monitor.snapshot()

        return frame_latency

    def _draw_resource_overlay(self, frame, frame_latency: float) -> None:
        dt = frame_latency
        fps = 1.0 / dt if dt > 0 else 0.0

        line1 = f"FPS(inst): {fps:.1f} | frame: {self.frame_idx}"
        y = 20

        def draw_line(text: str, y_coord: int, color=(0, 255, 255)):
            cv2.putText(
                frame,
                text,
                (10, y_coord),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                thickness=2,
            )
            cv2.putText(
                frame,
                text,
                (10, y_coord),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                thickness=1,
            )

        draw_line(line1, y)

        if self.last_res is not None:
            y += 20
            draw_line(
                f"FPS(avg): {self.last_res['avg_fps']:.1f} | "
                f"lat(avg/max): {self.last_res['avg_latency_ms']:.1f}/"
                f"{self.last_res['max_latency_ms']:.1f} ms",
                y,
            )
            y += 20
            draw_line(
                f"CPU: {self.last_res['cpu_percent']:.0f}% | "
                f"RAM: {self.last_res['rss_mb']:.1f} MB | ",
                y,
            )

    def _handle_key(self, frame) -> bool:
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            return False

        if key == ord("s"):
            save_frame(frame, self.frame_idx)

        elif key == ord("p"):
            while True:
                key2 = cv2.waitKey(0) & 0xFF
                if key2 == ord("p"):
                    break
                elif key2 == ord("q"):
                    return False
                elif key2 == ord("s"):
                    save_frame(frame, self.frame_idx)

        return True

    # Processing
    def _read_and_preprocess_frame(self):
        # Pull frame
        ret, frame = self.stream.read()

        if not ret or frame is None:
            return False, None, None, None

        # Resize to fixed 1920x1080 (technically doesnt matter for YOLO but keep performance consistent)
        frame = cv2.resize(
            frame, (TARGET_W_PX, TARGET_H_PX), interpolation=cv2.INTER_LINEAR
        )

        # Convert to grayscale (Optical flow works best on single channel imagery)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Start with empty flow
        flow = None

        if self.prev_gray is not None:
            # Compute per pixel optical flow using Farneback algorithm
            flow = cv2.calcOpticalFlowFarneback(
                self.prev_gray,  # prev image at t-1
                gray,  # current image
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0,
            )

        self.prev_gray = gray
        return True, frame, gray, flow

    def _run_inference_and_tracking(self, frame, flow):
        # Poll trackbars for update
        self._update_params_from_trackbars()

        # Update detecetor
        detections = self.detector.detect(frame, frame_index=self.frame_idx)
        # Update tracks
        tracks = self.tracker.update(detections, self.frame_idx)

        # Update tracks
        if flow is not None:
            for track in tracks:
                update_track_motion(track, flow)

        return tracks

    # Main loop
    def run(self) -> None:
        while True:
            frame_start = time.time()
            ok, frame, _gray, flow = self._read_and_preprocess_frame()
            if not ok or frame is None or frame.size == 0:
                break

            tracks = self._run_inference_and_tracking(frame, flow)

            self._draw_tracks(frame, tracks)
            frame_latency = self._update_resource_monitor(frame_start)
            self._draw_resource_overlay(frame, frame_latency)

            cv2.imshow(WINDOW_NAME, frame)

            if not self._handle_key(frame):
                break

            self.frame_idx += 1


def run(source: Path, weights_path: Path) -> None:
    runtime = AppRuntime(source=source, weights_path=weights_path)
    runtime.run()
