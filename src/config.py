# Model Configuration
MODEL_PATH = "yolo11n.pt"
PERSON_CLASS_ID = 0
IMAGE_SIZE = 1280
CONFIDENCE_THRESHOLD = 0.05
NMS_IOU_THRESHOLD = 0.50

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
VIDEO_DURATION = 10 #videoumuzun ilk 10 saniyesi