from pathlib import Path


# Path stuff
def get_project_root() -> Path:
    """Locate the project root by finding the directory containing pyproject.toml."""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists():
            return parent


# PATHS
PROJECT_ROOT: Path = get_project_root()
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"

# YOLO CLASS LABELS OF INTEREST
TAXONOMY = {
    "vehicle": {
        "bicycle",
        "car",
        "motorcycle",
        "bus",
        "train",
        "truck",
        "boat",
        "airplane",
    },
    "person": {"person"},
}

ALLOWED_LABELS = set().union(*TAXONOMY.values())

# IMAGE PARAMS
TARGET_W_PX = 1280
TARGET_H_PX = 720

# DETECTOR PARAMS
MIN_CONFIDENCE_DEFAULT = 0.25

# TRACKER PARAMS
IOU_DEFAULT = 0.2
MAX_MISSES_DEFAULT = 5

# RUNTIME
SNAPSHOT_FREQ = 5  # frame frequency for capturing process resource stats
WINDOW_NAME = "YOLO_CV2_SENSOR_FUSION_DEMO_vF"
