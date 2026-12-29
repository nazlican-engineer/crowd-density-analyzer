import matplotlib.pyplot as plt
import mplcursors
from pathlib import Path
from itertools import product
from ultralytics import YOLO
import csv
import  numpy as np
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

        index = int(round(sel.index))

        confidence = sel.artist.get_xdata()[index]
        performance = sel.artist.get_ydata()[index]

        sel.annotation.set_text(
            f"{sel.artist.get_label()}\n"
            f"Confidence: {confidence:.2f}\n"
            f"Performance: {performance:.2f}%"
        )
    plt.show()

def plot_nms_iou_results(results):

    filtered_results = [
        result for result in results
        if result["confidence"] == 0.05
    ]

    nms_iou_values = [
        result["nms_iou"] for result in filtered_results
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
        nms_iou_values,
        precision_values,
        marker="o",
        label="Precision"
    )

    plt.plot(
        nms_iou_values,
        recall_values,
        marker="o",
        label="Recall"
    )

    plt.plot(
        nms_iou_values,
        f1_values,
        marker="o",
        label="F1 Score"
    )

    plt.title("Model Performance vs NMS IoU Threshold")
    plt.xlabel("NMS IoU Threshold")
    plt.ylabel("Performance (%)")

    plt.xticks(nms_iou_values)
    plt.ylim(0, 100)

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    plt.savefig(
        output_dir / "nms_iou_performance.png",
        dpi=300
    )

    cursor = mplcursors.cursor(hover=True)

def plot_mae_results(results):

    plt.figure(figsize=(12, 6))

    for confidence in CONFIDENCE_VALUES:

        filtered_results = [
            result for result in results
            if result["confidence"] == confidence
        ]

        nms_iou_values = [
            result["nms_iou"]
            for result in filtered_results
        ]

        mae_values = [
            result["mae"]
            for result in filtered_results
        ]

        plt.plot(
            nms_iou_values,
            mae_values,
            marker="o",
            label=f"Confidence: {confidence:.2f}"
        )

    plt.title("Mean Absolute Error vs NMS IoU Threshold")
    plt.xlabel("NMS IoU Threshold")
    plt.ylabel("MAE (People per Image)")

    plt.xticks(NMS_IOU_VALUES)
    plt.ylim(bottom=0)

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    plt.savefig(
        output_dir / "mae_performance.png",
        dpi=300
    )

    cursor = mplcursors.cursor(hover=True)

    @cursor.connect("add")
    def show_annotation(sel):

        index = int(round(sel.index))

        nms_iou = sel.artist.get_xdata()[index]
        mae = sel.artist.get_ydata()[index]

        sel.annotation.set_text(
            f"{sel.artist.get_label()}\n"
            f"NMS IoU: {nms_iou:.2f}\n"
            f"MAE: {mae:.2f}"
        )

    plt.show()

    @cursor.connect("add")
    def show_annotation(sel):

        index = int(round(sel.index))

        nms_iou = sel.artist.get_xdata()[index]
        performance = sel.artist.get_ydata()[index]

        sel.annotation.set_text(
            f"{sel.artist.get_label()}\n"
            f"NMS IoU: {nms_iou:.2f}\n"
            f"Performance: {performance:.2f}%"
        )

    plt.show()

def plot_f1_heatmap(results):

    f1_matrix = np.zeros(
        (len(CONFIDENCE_VALUES), len(NMS_IOU_VALUES))
    )

    for result in results:

        row = CONFIDENCE_VALUES.index(
            result["confidence"]
        )

        col = NMS_IOU_VALUES.index(
            result["nms_iou"]
        )

        f1_matrix[row, col] = result["f1_score"] * 100

    plt.figure(figsize=(10, 7))

    heatmap = plt.imshow(
        f1_matrix,
        cmap="RdYlGn",
        aspect="auto"
    )

    plt.colorbar(heatmap, label="F1 Score (%)")

    plt.xticks(
        range(len(NMS_IOU_VALUES)),
        NMS_IOU_VALUES
    )

    plt.yticks(
        range(len(CONFIDENCE_VALUES)),
        CONFIDENCE_VALUES
    )

    for row in range(len(CONFIDENCE_VALUES)):

        for col in range(len(NMS_IOU_VALUES)):

            plt.text(
                col,
                row,
                f"{f1_matrix[row, col]:.2f}",
                ha="center",
                va="center",
                color="black"
            )

    plt.title("F1 Score Heatmap")
    plt.xlabel("NMS IoU Threshold")
    plt.ylabel("Confidence Threshold")

    plt.tight_layout()

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    plt.savefig(
        output_dir / "f1_heatmap.png",
        dpi=300
    )

    plt.show()

def plot_mae_heatmap(results):

    mae_matrix = np.zeros(
        (len(CONFIDENCE_VALUES), len(NMS_IOU_VALUES))
    )

    for result in results:

        row = CONFIDENCE_VALUES.index(
            result["confidence"]
        )

        col = NMS_IOU_VALUES.index(
            result["nms_iou"]
        )

        mae_matrix[row, col] = result["mae"]

    plt.figure(figsize=(10, 7))

    heatmap = plt.imshow(
        mae_matrix,
        cmap="RdYlGn_r",
        aspect="auto"
    )

    plt.colorbar(
        heatmap,
        label="MAE (People per Image)"
    )

    plt.xticks(
        range(len(NMS_IOU_VALUES)),
        NMS_IOU_VALUES
    )

    plt.yticks(
        range(len(CONFIDENCE_VALUES)),
        CONFIDENCE_VALUES
    )

    for row in range(len(CONFIDENCE_VALUES)):

        for col in range(len(NMS_IOU_VALUES)):

            plt.text(
                col,
                row,
                f"{mae_matrix[row, col]:.2f}",
                ha="center",
                va="center",
                color="black"
            )

    plt.title("MAE Heatmap")
    plt.xlabel("NMS IoU Threshold")
    plt.ylabel("Confidence Threshold")

    plt.tight_layout()

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    plt.savefig(
        output_dir / "mae_heatmap.png",
        dpi=300
    )

    plt.show()

def find_best_parameters(results):

    best_f1 = max(
        results,
        key=lambda result: result["f1_score"]
    )

    best_mae = min(
        results,
        key=lambda result: result["mae"]
    )

    print("\n--- Best F1 Score Parameters ---")

    print(f"Confidence: {best_f1['confidence']:.2f}")
    print(f"NMS IoU: {best_f1['nms_iou']:.2f}")
    print(f"Precision: {best_f1['precision']:.2%}")
    print(f"Recall: {best_f1['recall']:.2%}")
    print(f"F1 Score: {best_f1['f1_score']:.2%}")
    print(f"MAE: {best_f1['mae']:.2f}")

    print("\n--- Best MAE Parameters ---")

    print(f"Confidence: {best_mae['confidence']:.2f}")
    print(f"NMS IoU: {best_mae['nms_iou']:.2f}")
    print(f"Precision: {best_mae['precision']:.2%}")
    print(f"Recall: {best_mae['recall']:.2%}")
    print(f"F1 Score: {best_mae['f1_score']:.2%}")
    print(f"MAE: {best_mae['mae']:.2f}")

    return best_f1, best_mae

def plot_baseline_comparison(results):

    baseline = next(
        result for result in results
        if result["confidence"] == 0.03
        and result["nms_iou"] == 0.50
    )

    best_f1, best_mae = find_best_parameters(results)

    models = [baseline, best_f1, best_mae]

    labels = ["Baseline", "Best F1", "Best MAE"]

    metrics = ["precision", "recall", "f1_score"]

    metric_labels = ["Precision", "Recall", "F1 Score"]

    x = np.arange(len(metrics))

    width = 0.25

    plt.figure(figsize=(12, 6))

    for index, model in enumerate(models):

        values = [
            model[metric] * 100
            for metric in metrics
        ]

        bars = plt.bar(
            x + (index - 1) * width,
            values,
            width,
            label=labels[index]
        )

        plt.bar_label(bars, fmt="%.2f%%", padding=3)

    plt.title("Baseline vs Optimized Model")
    plt.ylabel("Performance (%)")

    plt.xticks(x, metric_labels)
    plt.ylim(0, 100)

    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    plt.savefig(
        output_dir / "baseline_comparison.png",
        dpi=300
    )

    plt.figure(figsize=(9, 6))

    mae_values = [
        model["mae"] for model in models
    ]

    bars = plt.bar(
        labels,
        mae_values,
        color=["gray", "steelblue", "seagreen"]
    )

    plt.bar_label(bars, fmt="%.2f", padding=3)

    plt.title("Counting Error Comparison")
    plt.ylabel("MAE (People per Image)")

    plt.ylim(0, max(mae_values) * 1.2)

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "baseline_mae_comparison.png",
        dpi=300
    )

    plt.show()   

def save_optimization_results(results):

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    csv_path = output_dir / "optimization_results.csv"

    fieldnames = [
        "confidence",
        "nms_iou",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1_score",
        "mae"
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()

        writer.writerows(results)

    print(f"Optimization results saved to: {csv_path}")
    return results

def load_optimization_results():

    csv_path = Path("outputs/optimization_results.csv")

    results = []

    with open(csv_path, "r", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for row in reader:

            result = {
                "confidence": float(row["confidence"]),
                "nms_iou": float(row["nms_iou"]),
                "tp": int(row["tp"]),
                "fp": int(row["fp"]),
                "fn": int(row["fn"]),
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1_score": float(row["f1_score"]),
                "mae": float(row["mae"])
            }

            results.append(result)

    return results

if __name__ == "__main__":

    results = run_optimization()

    save_optimization_results(results)

    plot_optimization_results(results)