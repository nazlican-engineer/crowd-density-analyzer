import matplotlib.pyplot as plt
import mplcursors
from pathlib import Path
from itertools import product
from ultralytics import YOLO

from src.evaluation import (
    load_ground_truth,
    get_predictions,
    match_boxes,
    calculate_metrics,
    IMAGE_DIR,
    MODEL_PATH,
    EVALUATION_IOU_THRESHOLD
)

CONFIDENCE_VALUES = [0.03, 0.05, 0.10, 0.15, 0.25]

NMS_IOU_VALUES = [0.10, 0.20, 0.30, 0.50, 0.70]

def run_optimization():

    model = YOLO(MODEL_PATH)
    ground_truth = load_ground_truth()

    combinations = list(
        product(CONFIDENCE_VALUES, NMS_IOU_VALUES)
    )

    results = []

    print(f"Total combinations: {len(combinations)}")

    for index, (confidence, nms_iou) in enumerate(
        combinations, start=1
    ):

        result = evaluate_combination(
            model,
            ground_truth,
            confidence,
            nms_iou
        )

        results.append(result)

        print(
            f"\nExperiment {index}/{len(combinations)}"
        )

        print(f"Confidence: {confidence:.2f}")
        print(f"NMS IoU: {nms_iou:.2f}")
        print(f"Precision: {result['precision']:.2%}")
        print(f"Recall: {result['recall']:.2%}")
        print(f"F1 Score: {result['f1_score']:.2%}")
        print(f"MAE: {result['mae']:.2f}")
        print("-" * 35)

    return results


def evaluate_combination(
    model,
    ground_truth,
    confidence_threshold,
    nms_iou_threshold
):
    total_tp = 0
    total_fp = 0
    total_fn = 0

    absolute_errors = []

    for image_name, data in ground_truth.items():

        image_path = IMAGE_DIR / image_name

        predictions = get_predictions(
            model,
            image_path,
            confidence_threshold,
            nms_iou_threshold
        )

        tp, fp, fn = match_boxes(
            data["boxes"],
            predictions["boxes"],
            iou_threshold=EVALUATION_IOU_THRESHOLD
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

        absolute_error = abs(
            data["people_count"] - predictions["people_count"]
        )

        absolute_errors.append(absolute_error)

    precision, recall, f1_score = calculate_metrics(
        total_tp,
        total_fp,
        total_fn
    )

    mae = sum(absolute_errors) / len(absolute_errors)

    return {
        "confidence": confidence_threshold,
        "nms_iou": nms_iou_threshold,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "mae": mae
    }

def plot_optimization_results(results):

    filtered_results = [
        result for result in results
        if result["nms_iou"] == 0.50
    ]

    confidence_values = [
        result["confidence"] for result in filtered_results
    ]

    precision_values = [
        result["precision"] * 100 for result in filtered_results
    ]

    recall_values = [
        result["recall"] * 100 for result in filtered_results
    ]

    f1_values = [
        result["f1_score"] * 100 for result in filtered_results
    ]

    plt.figure(figsize=(12, 6))

    plt.plot(
        confidence_values,
        precision_values,
        marker="o",
        label="Precision"
    )

    plt.plot(
        confidence_values,
        recall_values,
        marker="o",
        label="Recall"
    )

    plt.plot(
        confidence_values,
        f1_values,
        marker="o",
        label="F1 Score"
    )

    plt.title("Model Performance vs Confidence Threshold")
    plt.xlabel("Confidence Threshold")
    plt.ylabel("Performance (%)")

    plt.xticks(confidence_values)
    plt.ylim(0, 100)

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    plt.savefig(
        output_dir / "confidence_performance.png",
        dpi=300
    )

    cursor = mplcursors.cursor(hover=True)

    @cursor.connect("add")
    def show_annotation(sel):
        confidence, performance = sel.target

        sel.annotation.set_text(
            f"{sel.artist.get_label()}\n"
            f"Confidence: {confidence:.2f}\n"
            f"Performance: {performance:.2f}%"
        )

    plt.show()


if __name__ == "__main__":
    results = run_optimization()
    plot_optimization_results(results)