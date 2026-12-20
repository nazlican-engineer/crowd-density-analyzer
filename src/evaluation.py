import json
import cv2
import numpy as np

from pathlib import Path
from ultralytics import YOLO


# Dosya ve klasör ayarları
ANNOTATIONS_DIR = Path("data/annotations")
IMAGE_DIR = Path("data/evaluation")

MODEL_PATH = "yolo11n.pt"

CONFIDENCE_THRESHOLD = 0.03


# Manuel etiketleri yükle
def load_ground_truth():

    ground_truth = {}

    for annotation_path in sorted(
        ANNOTATIONS_DIR.glob("*.json")
    ):

        with open(
            annotation_path,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if data["people_count"] != len(data["boxes"]):

            raise ValueError(
                f"Annotation count mismatch: {annotation_path}"
            )

        ground_truth[data["image"]] = {
            "people_count": data["people_count"],
            "boxes": data["boxes"]
        }

    return ground_truth


# YOLO modelinin tahminlerini al
def get_predictions(model, image_path):

    image = cv2.imdecode(
        np.fromfile(str(image_path), dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:

        raise ValueError(
            f"Image could not be loaded: {image_path}"
        )

    results = model(
        image,
        classes=[0],
        conf=CONFIDENCE_THRESHOLD,
        verbose=False
    )

    predicted_boxes = results[0].boxes.xyxy.cpu().numpy()

    return {
        "people_count": len(predicted_boxes),
        "boxes": predicted_boxes.tolist()
    }

# Manuel etiketleri ve model tahminlerini karşılaştır
def visualize_comparison(
    image_path,
    ground_truth_boxes,
    predicted_boxes
):

    image = cv2.imdecode(
        np.fromfile(str(image_path), dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError(
            f"Image could not be loaded: {image_path}"
        )

    # Manuel kutuları yeşil renkte çiz
    for box in ground_truth_boxes:

        x1, y1, x2, y2 = map(int, box)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

    # Modelin kutularını mavi renkte çiz
    for box in predicted_boxes:

        x1, y1, x2, y2 = map(int, box)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2
        )

    # Görüntüyü ekranda göster
    cv2.namedWindow(
        "Evaluation Comparison",
        cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO
    )

    cv2.resizeWindow(
        "Evaluation Comparison",
        1200,
        700
    )

    cv2.imshow("Evaluation Comparison", image)

    cv2.waitKey(0)

    cv2.destroyAllWindows()
# Model değerlendirmesini gerçekleştir
# Model değerlendirmesini gerçekleştir
def evaluate_model():

    ground_truth = load_ground_truth()

    model = YOLO(MODEL_PATH)

    for image_name, data in ground_truth.items():

        image_path = IMAGE_DIR / image_name

        predictions = get_predictions(
            model,
            image_path
        )

        actual_count = data["people_count"]

        predicted_count = predictions["people_count"]

        absolute_error = abs(
            actual_count - predicted_count
        )

        print(f"\nImage: {image_name}")
        print(f"Ground Truth: {actual_count}")
        print(f"Prediction: {predicted_count}")
        print(f"Absolute Error: {absolute_error}")

        print("-" * 35)

        # Manuel etiketleri ve model tahminlerini göster
        visualize_comparison(
            image_path,
            data["boxes"],
            predictions["boxes"]
        )


if __name__ == "__main__":

    evaluate_model()