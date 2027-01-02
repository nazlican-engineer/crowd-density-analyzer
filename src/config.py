# Model Configuration
MODEL_PATH = "yolo11n.pt"
PERSON_CLASS_ID = 0
IMAGE_SIZE = 960
CONFIDENCE_THRESHOLD = 0.10
NMS_IOU_THRESHOLD = 0.50


# Tracking Configuration
TRACKER_CONFIG = "bytetrack.yaml"
TRACK_HISTORY_LENGTH = 30

# Motion Visualization
MOTION_DISPLAY_MODE = "arrow"
MOTION_LOOKBACK = 10
MOTION_MIN_DISTANCE = 3
MOTION_ARROW_LENGTH = 25

# Image Configuration
IMAGE_PATH = "data/sample.jpg"
DISPLAY_WIDTH = 960
DISPLAY_HEIGHT = 640

# Crowd Density Configuration
GRID_ROWS = 3
GRID_COLS = 3

# Density Thresholds
LOW_DENSITY_MAX = 4
MEDIUM_DENSITY_MAX = 7

# Density Visualization Configuration
DENSITY_ALPHA = 0.25

DENSITY_COLORS = {
    "EMPTY": (128, 128, 128),
    "LOW": (0, 255, 0),
    "MEDIUM": (0, 255, 255),
    "HIGH": (0, 0, 255)
}

# Video Configuration
VIDEO_PATH = "data/sample.mp4"
VIDEO_DURATION = 13 #videoumuzun ilk 10 saniyesi

# Line crossing configuration
LINE_POSITION_RATIO = 0.50
LINE_CROSSING_MARGIN = 5
LINE_COLOR = (0, 165, 255)
LINE_THICKNESS = 2