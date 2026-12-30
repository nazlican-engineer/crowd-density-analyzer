
import csv
import time
from pathlib import Path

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


# Experiment Configuration

IMAGE_SIZE_VALUES = [640, 960, 1280]

CONFIDENCE_THRESHOLD = 0.05
NMS_IOU_THRESHOLD = 0.50

OUTPUT_DIR = Path("outputs")


# Evaluate a Single Resolution

def evaluate_resolution(model, ground_truth, image_size):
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
            CONFIDENCE_THRESHOLD,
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
        "confidence": CONFIDENCE_THRESHOLD,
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


# Model Warm-up

def warm_up_model(model, ground_truth, image_size):
    for image_name in ground_truth:
        get_predictions(
            model,
            IMAGE_DIR / image_name,
            CONFIDENCE_THRESHOLD,
            NMS_IOU_THRESHOLD,
            image_size
        )


# Run Resolution Optimization

def run_resolution_optimization():
    model = YOLO(MODEL_PATH)
    ground_truth = load_ground_truth()

    if not ground_truth:
        raise ValueError("No ground truth annotations found.")

    results = []

    for image_size in IMAGE_SIZE_VALUES:

        print(f"\nTesting Image Size: {image_size}")
        print("Warming up model...")

        warm_up_model(
            model,
            ground_truth,
            image_size
        )

        result = evaluate_resolution(
            model,
            ground_truth,
            image_size
        )

        results.append(result)

        print("-" * 45)
        print(f"Image Size: {image_size}")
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


# Save Results to CSV

def save_resolution_results(results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "resolution_results.csv"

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


# Load Saved Results

def load_resolution_results():
    input_path = OUTPUT_DIR / "resolution_results.csv"

    results = []

    with open(
        input_path,
        "r",
        encoding="utf-8"
    ) as file:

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


# Find Best Resolutions

def find_best_resolutions(results):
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
    print(f"F1 Score: {best_f1['f1_score']:.2%}")

    print("\n--- Lowest MAE ---")
    print(f"Image Size: {best_mae['image_size']}")
    print(f"MAE: {best_mae['mae']:.2f}")

    print("\n--- Fastest Resolution ---")
    print(f"Image Size: {fastest['image_size']}")
    print(
        f"Average Processing Time: "
        f"{fastest['average_processing_time']:.2f} ms"
    )

    return best_f1, best_mae, fastest


# Precision, Recall and F1 Score Comparison

def plot_resolution_performance(results):
    image_sizes = [
        result["image_size"] for result in results
    ]

    precision_values = [
        result["precision"] * 100 for result in results
    ]

    recall_values = [
        result["recall"] * 100 for result in results
    ]

    f1_values = [
        result["f1_score"] * 100 for result in results
    ]

    plt.figure(figsize=(10, 6))

    plt.plot(
        image_sizes,
        precision_values,
        marker="o",
        label="Precision"
    )

    plt.plot(
        image_sizes,
        recall_values,
        marker="o",
        label="Recall"
    )

    plt.plot(
        image_sizes,
        f1_values,
        marker="o",
        label="F1 Score"
    )

    plt.title("Detection Performance by Image Size")
    plt.xlabel("Image Size")
    plt.ylabel("Performance (%)")
    plt.xticks(image_sizes)
    plt.ylim(0, 105)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "resolution_performance.png",
        dpi=300
    )


# MAE Comparison

def plot_resolution_mae(results):
    image_sizes = [
        str(result["image_size"]) for result in results
    ]

    mae_values = [
        result["mae"] for result in results
    ]

    plt.figure(figsize=(8, 5))

    bars = plt.bar(image_sizes, mae_values)

    plt.bar_label(bars, fmt="%.2f", padding=3)

    plt.title("MAE by Image Size")
    plt.xlabel("Image Size")
    plt.ylabel("Mean Absolute Error")
    plt.grid(axis="y", alpha=0.3)
    plt.margins(y=0.15)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "resolution_mae.png",
        dpi=300
    )


# Processing Time Comparison

def plot_resolution_speed(results):
    image_sizes = [
        str(result["image_size"]) for result in results
    ]

    processing_times = [
        result["average_processing_time"]
        for result in results
    ]

    plt.figure(figsize=(8, 5))

    bars = plt.bar(image_sizes, processing_times)

    plt.bar_label(bars, fmt="%.2f ms", padding=3)

    plt.title("Processing Time by Image Size")
    plt.xlabel("Image Size")
    plt.ylabel("Average Processing Time (ms)")
    plt.grid(axis="y", alpha=0.3)
    plt.margins(y=0.15)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "resolution_speed.png",
        dpi=300
    )


# Accuracy-Speed Trade-off

def plot_accuracy_speed_tradeoff(results):
    plt.figure(figsize=(9, 6))

    for result in results:
        processing_time = result["average_processing_time"]
        f1_score = result["f1_score"] * 100
        image_size = result["image_size"]

        plt.scatter(
            processing_time,
            f1_score,
            s=120,
            label=f"Image Size: {image_size}"
        )

        plt.annotate(
            str(image_size),
            (processing_time, f1_score),
            xytext=(8, 8),
            textcoords="offset points"
        )

    plt.title("Accuracy-Speed Trade-off")
    plt.xlabel("Average Processing Time (ms)")
    plt.ylabel("F1 Score (%)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.margins(0.2)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "resolution_accuracy_speed.png",
        dpi=300
    )


# Main Execution

if __name__ == "__main__":

    results = run_resolution_optimization()

    save_resolution_results(results)

    find_best_resolutions(results)

    plot_resolution_performance(results)
    plot_resolution_mae(results)
    plot_resolution_speed(results)
    plot_accuracy_speed_tradeoff(results)

    plt.show()
