import numpy as np

from app.data_models.entities import Track


def update_track_motion(track: Track, flow: np.ndarray) -> None:
    """
    Simple function to update state of track's average velocity (pixels/frame) based on motion flow.
    """
    # Get the coords of the bbox
    x1, y1, x2, y2 = track.bbox

    # Get the height and width of the flow
    h, w = flow.shape[:2]

    # Clamp bbox to image bounds (rare but can happen)
    x1c = max(0, min(w - 1, x1))
    x2c = max(0, min(w, x2))
    y1c = max(0, min(h - 1, y1))
    y2c = max(0, min(h, y2))

    # Sanity check, only positive area
    if x2c <= x1c or y2c <= y1c:
        return

    # Crop flow array to just this bounding box
    region = flow[y1c:y2c, x1c:x2c]

    # Sanity check for 0 area bounding box
    if region.size == 0:
        return

    # Get speed average by averaging over entire bounding box
    vx = float(region[..., 0].mean())  # Average of all x dir velocity components
    vy = float(region[..., 1].mean())  # Average of all y dir velocity components

    # Compute speed as magnitude of velocity vector (pixels per frame)
    speed = (vx**2 + vy**2) ** 0.5

    # Simple threshold in pixels/frame
    moving = speed > 0.5

    # Coarse direction label
    if speed < 1e-3:
        direction = "still"
    else:
        if abs(vx) > abs(vy):
            direction = (
                "right" if vx > 0 else "left"
            )  # If moving more horizontally direction is right (+'ve) or left (-'ve)
        else:
            direction = (
                "up" if vy > 0 else "down"
            )  # If moving more vertically direction is up (+'ve) or down (-'ve)

    # Update state
    track.vx = vx
    track.vy = vy
    track.speed = speed
    track.moving = moving
    track.direction = direction
