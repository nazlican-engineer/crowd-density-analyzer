from ultralytics import YOLO

from src.config import (
    MODEL_PATH,
    PERSON_CLASS_ID,
    CONFIDENCE_THRESHOLD,
    NMS_IOU_THRESHOLD
)


def load_model():
    return YOLO(MODEL_PATH)


def detect_people(model, image):
    results = model(
        image,
        classes=[PERSON_CLASS_ID],
        conf=CONFIDENCE_THRESHOLD,
        iou=NMS_IOU_THRESHOLD
    )

    boxes = results[0].boxes

    return boxes