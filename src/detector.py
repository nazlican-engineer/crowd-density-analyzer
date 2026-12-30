from ultralytics import YOLO

from src.config import (
    MODEL_PATH,
    PERSON_CLASS_ID,
    IMAGE_SIZE,
    CONFIDENCE_THRESHOLD,
    NMS_IOU_THRESHOLD
)


def load_model():
    return YOLO(MODEL_PATH)


def detect_people(model, image):

    results = model(
        image,
        classes=[PERSON_CLASS_ID],
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        iou=NMS_IOU_THRESHOLD,
        verbose=False
    )

    return results[0].boxes