## Overview

This codebase implements a real-time object detection, tracking, and motion-analysis system built on top of YOLO and OpenCV’s dense optical flow. It can consume video streams, detect and localize objects from the COCO80 dataset [4] within a configurable hierarchy, assign persistent tracking IDs, and estimate per-object motion—including speed, direction, and movement state.

The system also exposes real-time adjustable parameters (such as confidence and IoU thresholds), enabling interactive tuning and exploration of detection and tracking behavior.

<p align="center">
  <img src="frames/airplane.png" width="900" /><br/>
  <em>Figure 1 — Aircraft detection, tracking, and motion vectors.</em>
</p>

<p align="center">
  <img src="frames/highway.png" width="900" /><br/>
  <em>Figure 2 — Multi-vehicle detection and tracking on highway footage.</em>
</p>

## Instructions

### Prerequisites

- Download and place a .mp4 video in data/.
- Download and place YOLO weights .pt file in models/. Weights are available at the YOLO [GitHub repo](https://github.com/ultralytics/ultralytics).
- Note the default behaviour is to use `yolo11s` as the weights argument and `airplane` as the video argument.

### With uv

```bash
uv sync
cd src
uv run -m app.app -- --video <VIDEO FILE NO EXTENSION> --weights <YOLO WEIGHTS FILE NO EXTENSION>
```

### Without uv

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
cd src
python3 -m app.app --video <VIDEO FILE NO EXTENSION> --weights <YOLO WEIGHTS FILE NO EXTENSION>
```

## Data Flow and Architecture

Step-by-step walkthrough of data flow:

1. Upon execution of the main entrypoint, `app/app.py`, a runtime instance is instantiated with the user-supplied video and YOLO weights.
2. The runtime, defined in `app/core/runtime.py`, constructs the YOLO-based detector, the tracker, the resource monitor, and enters a loop that orchestrates frame-by-frame processing.
3. For each frame, the image is resized to a fixed resolution and converted to grayscale; dense optical flow is then computed using the Farneback algorithm [3] in `_read_and_preprocess_frame()`.
4. In `_run_inference_and_tracking()`, the resized frame is passed through the YOLO-based detector, which returns a list of `Detection` objects.
5. Tracks are computed and updated using greedy intersection-over-union (IoU) tracking [2] in the `Tracker`’s `_match_detections_to_tracks()` method.
6. Telemetry and resource utilization are updated, motion attributes are attached to each `Track` using `update_track_motion()`, and the full overlay is rendered on top of the video feed.

Three custom types (Python `dataclasses`) are defined in `app/data_models/entities.py`:

- `BBox` represents a bounding box as a tuple of four integers `(x1, y1, x2, y2)`.
- `Detection` represents a single model detection, including bounding box, confidence, COCO class ID, COCO label, and frame index.
- `Track` represents a tracked object over time, including track ID, label, bounding box, confidence, mean flow in x/y (pixels/frame), speed (pixels/frame), moving flag, direction label (e.g., `left`, `right`, `up`, `down`), age in frames, number of hits, and number of misses.

Key components relevant to the pipeline are:

- The `Detector` class (`app/core/detector.py`). This class is responsible for producing the system’s semantic understanding of each frame. It wraps a YOLO model and exposes a simple interface that accepts a frame and returns a list of Detection objects.

- The `Tracker` class (`app/core/tracker.py`). This class persists identity across frames by implementing a lightweight greedy IoU-based strategy that pairs new detections with existing tracks based on spatial overlap. When detections cannot be matched, the tracker increments a miss counter and eventually retires the track. When new detections appear, the tracker spawns new track IDs.

- The `update_track_motion()` function defined in (`app/core/motion.py`). This fuction computes per-pixel dynamics derived from dense optical flow. Given the flow field for the frame (extracted using [3] in the `runtime` module), it extracts the average horizontal and vertical motion within a track’s bounding box, computes a scalar speed, and infers a coarse direction of travel (left, right, up, down, or still).

## References

1. [YOLO](https://github.com/ultralytics/ultralytics)
2. [Greedy IoU tracking](http://elvera.nue.tu-berlin.de/files/1517Bochinski2017.pdf)
3. [Motion flow](https://docs.opencv.org/3.4/d4/dee/tutorial_optical_flow.html)
4. [COCO80](https://cocodataset.org/#home)
