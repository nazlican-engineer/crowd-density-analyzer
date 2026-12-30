import csv
import time
from pathlib import Path
from itertools import product

import numpy as np
import matplotlib.pyplot as plt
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

IMAGE_SIZE_VALUES = [640, 960, 1280]

CONFIDENCE_VALUES = [0.03, 0.05, 0.10, 0.15, 0.25]

NMS_IOU_THRESHOLD = 0.50

OUTPUT_DIR = Path("outputs")

def evaluate_combination(
    model,
    ground_truth,
    image_size,
    confidence_threshold
):
    total_tp = 0
    total_fp = 0
    total_fn = 0

    absolute_errors = []
    processing_times = []

    for image_name, annotation in ground_truth.items():
        image_path = IMAGE_DIR / image_name

        start_time = time.perf_counter()

        predictions = get_predictions(
            model,
            image_path,
            confidence_threshold,
            NMS_IOU_THRESHOLD,
            image_size
        )

        end_time = time.perf_counter()

        processing_time = (end_time - start_time) * 1000
        processing_times.append(processing_time)

        tp, fp, fn = match_boxes(
            annotation["boxes"],
            predictions["boxes"],
            EVALUATION_IOU_THRESHOLD
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

        absolute_error = abs(
            annotation["people_count"] -
            predictions["people_count"]
        )

        absolute_errors.append(absolute_error)

    precision, recall, f1_score = calculate_metrics(
        total_tp,
        total_fp,
        total_fn
    )

    mae = sum(absolute_errors) / len(absolute_errors)

    average_processing_time = (
        sum(processing_times) / len(processing_times)
    )

    return {
        "image_size": image_size,
        "confidence": confidence_threshold,
        "nms_iou": NMS_IOU_THRESHOLD,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "mae": mae,
        "average_processing_time": average_processing_time
    }


def warm_up_model(
    model,
    ground_truth,
    image_size,
    confidence_threshold
):
    for image_name in ground_truth:
        get_predictions(
            model,
            IMAGE_DIR / image_name,
            confidence_threshold,
            NMS_IOU_THRESHOLD,
            image_size
        )


def run_joint_optimization():
    model = YOLO(MODEL_PATH)
    ground_truth = load_ground_truth()

    if not ground_truth:
        raise ValueError("No ground truth annotations found.")

    results = []

    combinations = list(
        product(IMAGE_SIZE_VALUES, CONFIDENCE_VALUES)
    )

    total_combinations = len(combinations)

    for index, (image_size, confidence_threshold) in enumerate(
        combinations,
        start=1
    ):
        print(f"\nExperiment {index}/{total_combinations}")
        print(f"Image Size: {image_size}")
        print(f"Confidence: {confidence_threshold}")
        print(f"NMS IoU: {NMS_IOU_THRESHOLD}")

        warm_up_model(
            model,
            ground_truth,
            image_size,
            confidence_threshold
        )

        result = evaluate_combination(
            model,
            ground_truth,
            image_size,
            confidence_threshold
        )

        results.append(result)

        print("-" * 45)
        print(f"TP: {result['tp']}")
        print(f"FP: {result['fp']}")
        print(f"FN: {result['fn']}")
        print(f"Precision: {result['precision']:.2%}")
        print(f"Recall: {result['recall']:.2%}")
        print(f"F1 Score: {result['f1_score']:.2%}")
        print(f"MAE: {result['mae']:.2f}")
        print(
            f"Average Processing Time: "
            f"{result['average_processing_time']:.2f} ms"
        )

    return results


def find_best_combination(results):
    best_f1 = max(
        results,
        key=lambda result: result["f1_score"]
    )

    best_mae = min(
        results,
        key=lambda result: result["mae"]
    )

    fastest = min(
        results,
        key=lambda result: result["average_processing_time"]
    )

    print("\n--- Best F1 Score ---")
    print(f"Image Size: {best_f1['image_size']}")
    print(f"Confidence: {best_f1['confidence']}")
    print(f"F1 Score: {best_f1['f1_score']:.2%}")

    print("\n--- Lowest MAE ---")
    print(f"Image Size: {best_mae['image_size']}")
    print(f"Confidence: {best_mae['confidence']}")
    print(f"MAE: {best_mae['mae']:.2f}")

    print("\n--- Fastest Combination ---")
    print(f"Image Size: {fastest['image_size']}")
    print(f"Confidence: {fastest['confidence']}")
    print(
        f"Processing Time: "
        f"{fastest['average_processing_time']:.2f} ms"
    )

    return best_f1, best_mae, fastest


def save_joint_results(results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "joint_optimization_results.csv"

    fieldnames = [
        "image_size",
        "confidence",
        "nms_iou",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1_score",
        "mae",
        "average_processing_time"
    ]

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved: {output_path}")



def load_joint_results():
    input_path = OUTPUT_DIR / "joint_optimization_results.csv"

    results = []

    with open(input_path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            result = {
                "image_size": int(row["image_size"]),
                "confidence": float(row["confidence"]),
                "nms_iou": float(row["nms_iou"]),
                "tp": int(row["tp"]),
                "fp": int(row["fp"]),
                "fn": int(row["fn"]),
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1_score": float(row["f1_score"]),
                "mae": float(row["mae"]),
                "average_processing_time": float(
                    row["average_processing_time"]
                )
            }

            results.append(result)

    return results


def plot_joint_heatmap(
    results,
    metric,
    title,
    filename,
    percentage=False,
    reverse_colors=False
):
    matrix = np.full(
        (len(CONFIDENCE_VALUES), len(IMAGE_SIZE_VALUES)),
        np.nan
    )

    for result in results:
        row = CONFIDENCE_VALUES.index(
            result["confidence"]
        )

        col = IMAGE_SIZE_VALUES.index(
            result["image_size"]
        )

        value = result[metric]

        if percentage:
            value *= 100

        matrix[row, col] = value

    cmap = "RdYlGn_r" if reverse_colors else "RdYlGn"

    plt.figure(figsize=(9, 6))

    plt.imshow(
        matrix,
        cmap=cmap,
        aspect="auto"
    )

    plt.colorbar()

    plt.xticks(
        range(len(IMAGE_SIZE_VALUES)),
        IMAGE_SIZE_VALUES
    )

    plt.yticks(
        range(len(CONFIDENCE_VALUES)),
        [f"{value:.2f}" for value in CONFIDENCE_VALUES]
    )

    for row in range(len(CONFIDENCE_VALUES)):
        for col in range(len(IMAGE_SIZE_VALUES)):

            value = matrix[row, col]

            if np.isnan(value):
                label = "N/A"
            elif percentage:
                label = f"{value:.2f}%"
            else:
                label = f"{value:.2f}"

            plt.text(
                col,
                row,
                label,
                ha="center",
                va="center",
                color="black"
            )

    plt.title(title)
    plt.xlabel("Image Size")
    plt.ylabel("Confidence Threshold")

    plt.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300
    )

def plot_all_joint_heatmaps(results):

    plot_joint_heatmap(
        results,
        "f1_score",
        "F1 Score Heatmap",
        "joint_f1_heatmap.png",
        percentage=True
    )

    plot_joint_heatmap(
        results,
        "precision",
        "Precision Heatmap",
        "joint_precision_heatmap.png",
        percentage=True
    )

    plot_joint_heatmap(
        results,
        "recall",
        "Recall Heatmap",
        "joint_recall_heatmap.png",
        percentage=True
    )

    plot_joint_heatmap(
        results,
        "mae",
        "MAE Heatmap",
        "joint_mae_heatmap.png",
        reverse_colors=True
    )

    plot_joint_heatmap(
        results,
        "average_processing_time",
        "Processing Time Heatmap (ms)",
        "joint_speed_heatmap.png",
        reverse_colors=True
    )

    plt.show()


if __name__ == "__main__":

    results = run_joint_optimization()

    save_joint_results(results)

    find_best_combination(results)

    plot_all_joint_heatmaps(results)