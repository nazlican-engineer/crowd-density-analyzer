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
NMS_IOU_THRESHOLD = 0.50
EVALUATION_IOU_THRESHOLD = 0.50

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
def get_predictions(
    model,
    image_path,
    confidence_threshold,
    nms_iou_threshold,
    image_size=640
):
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
    conf=confidence_threshold,
    iou=nms_iou_threshold,
    imgsz=image_size,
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

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection_area = intersection_width * intersection_height

    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union_area = box1_area + box2_area - intersection_area

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area



def match_boxes(ground_truth_boxes, predicted_boxes, iou_threshold=0.5):

    candidates = []

    for gt_index, gt_box in enumerate(ground_truth_boxes):

        for pred_index, pred_box in enumerate(predicted_boxes):

            iou = calculate_iou(gt_box, pred_box)

            if iou >= iou_threshold:
                candidates.append((iou, gt_index, pred_index))

    candidates.sort(reverse=True)

    matched_gt = set()
    matched_pred = set()

    for iou, gt_index, pred_index in candidates:

        if gt_index in matched_gt or pred_index in matched_pred:
            continue

        matched_gt.add(gt_index)
        matched_pred.add(pred_index)

    true_positives = len(matched_gt)

    false_positives = len(predicted_boxes) - true_positives

    false_negatives = len(ground_truth_boxes) - true_positives

    return true_positives, false_positives, false_negatives

def calculate_metrics(tp, fp, fn):

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    f1_score = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return precision, recall, f1_score


def evaluate_model():

    ground_truth = load_ground_truth()

    model = YOLO(MODEL_PATH)
    absolute_errors = []

    total_tp = 0
    total_fp = 0
    total_fn = 0
    for image_name, data in ground_truth.items():

        image_path = IMAGE_DIR / image_name

        predictions = get_predictions(
        model,
        image_path,
        CONFIDENCE_THRESHOLD,
        NMS_IOU_THRESHOLD
        )

        actual_count = data["people_count"]

        predicted_count = predictions["people_count"]

        absolute_error = abs(
            actual_count - predicted_count
        )

        true_positives, false_positives, false_negatives = match_boxes(
        data["boxes"],
        predictions["boxes"],
        iou_threshold=EVALUATION_IOU_THRESHOLD
        )

        precision, recall, f1_score = calculate_metrics(
        true_positives,
        false_positives,
        false_negatives
        )

        total_tp += true_positives
        total_fp += false_positives
        total_fn += false_negatives

        absolute_errors.append(absolute_error)

        print(f"\nImage: {image_name}")
        print(f"Ground Truth: {actual_count}")
        print(f"Prediction: {predicted_count}")
        print(f"Absolute Error: {absolute_error}")

        print("-" * 35)
        print(f"True Positives (TP): {true_positives}")
        print(f"False Positives (FP): {false_positives}")
        print(f"False Negatives (FN): {false_negatives}")
        print(f"Precision: {precision:.2%}")
        print(f"Recall: {recall:.2%}")
        print(f"F1 Score: {f1_score:.2%}")
        # Manuel etiketleri ve model tahminlerini göster
        visualize_comparison(
            image_path,
            data["boxes"],
            predictions["boxes"]
        )

    mae = sum(absolute_errors) / len(absolute_errors)
    print(f"\nMean Absolute Error (MAE): {mae:.2f}")
    overall_precision, overall_recall, overall_f1 = calculate_metrics(
    total_tp,
    total_fp,
    total_fn
    )

    print("\n--- Overall Model Performance ---")

    print(f"Total TP: {total_tp}")
    print(f"Total FP: {total_fp}")
    print(f"Total FN: {total_fn}")

    print(f"Overall Precision: {overall_precision:.2%}")
    print(f"Overall Recall: {overall_recall:.2%}")
    print(f"Overall F1 Score: {overall_f1:.2%}")

if __name__ == "__main__":

    evaluate_model()