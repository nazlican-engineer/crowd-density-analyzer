import cv2
import numpy as np
from src.density import get_density_level

from src.config import (
    DENSITY_ALPHA,
    DENSITY_COLORS
)

def draw_detections(image, boxes):

    annotated_image = image.copy()

    for box in boxes:

        # Bounding box koordinatlarını al
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        # Güven skorunu al
        confidence = float(box.conf[0])

        # İnsan etrafına kutu çiz
        cv2.rectangle(
            annotated_image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Güven skorunu yaz
        cv2.putText(
            annotated_image,
            f"{confidence:.2f}",
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    return annotated_image


def draw_people_count(image, people_count):

    cv2.putText(
        image,
        f"People Count: {people_count}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 0, 255),
        3
    )

    return image

def draw_people_centers(image, centers):

    for center_x, center_y in centers:

        cv2.circle(
            image,
            (int(center_x), int(center_y)),
            5,
            (0, 0, 255),
            -1
        )

    return image


def draw_grid(image, rows, cols):

    height, width = image.shape[:2]

    cell_width = width / cols
    cell_height = height / rows

    # Vertical lines
    for col in range(1, cols):

        x = int(col * cell_width)

        cv2.line(
            image,
            (x, 0),
            (x, height - 1),
            (255, 255, 255),
            2
        )

    # Horizontal lines
    for row in range(1, rows):

        y = int(row * cell_height)

        cv2.line(
            image,
            (0, y),
            (width - 1, y),
            (255, 255, 255),
            2
        )

    return image

def draw_grid_counts(image, grid_counts):

    height, width = image.shape[:2]

    rows, cols = grid_counts.shape

    cell_width = width / cols
    cell_height = height / rows

    for row in range(rows):

        for col in range(cols):

            count = grid_counts[row, col]

            level = get_density_level(count)

            color = DENSITY_COLORS[level]

            x = int(col * cell_width) + 15
            y = int(row * cell_height) + 15

            if row == 0 and col == 0:
                y += 50

            # Label background
            cv2.rectangle(
                image,
                (x, y),
                (x + 210, y + 80),
                (35, 35, 35),
                -1
            )

            # Density color indicator
            cv2.circle(
                image,
                (x + 15, y + 22),
                6,
                color,
                -1
            )

            # Density level
            cv2.putText(
                image,
                level,
                (x + 30, y + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            # People count
            cv2.putText(
                image,
                f"People: {count}",
                (x + 12, y + 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

    return image

def draw_density_overlay(image, grid_counts):

    overlay = image.copy()

    height, width = image.shape[:2]

    rows, cols = grid_counts.shape

    cell_width = width / cols
    cell_height = height / rows

    for row in range(rows):

        for col in range(cols):

            count = grid_counts[row, col]

            level = get_density_level(count)

            color = DENSITY_COLORS[level]

            x1 = int(col * cell_width)
            y1 = int(row * cell_height)

            x2 = int((col + 1) * cell_width) - 1
            y2 = int((row + 1) * cell_height) - 1

            cv2.rectangle(
                overlay,
                (x1, y1),
                (x2, y2),
                color,
                -1
            )

    return cv2.addWeighted(
        overlay,
        DENSITY_ALPHA,
        image,
        1 - DENSITY_ALPHA,
        0
    )


def draw_density_legend(image):

    height, width = image.shape[:2]

    legend_height = 100

    legend = np.full(
        (legend_height, width, 3),
        35,
        dtype=np.uint8
    )

    cv2.putText(
        legend,
        "DENSITY LEVELS",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    items = [
        ("EMPTY", "0"),
        ("LOW", "1-4"),
        ("MEDIUM", "5-7"),
        ("HIGH", "8+")
    ]

    item_width = width // len(items)

    for index, (level, label) in enumerate(items):

        x = index * item_width + 20

        color = DENSITY_COLORS[level]

        cv2.rectangle(
            legend,
            (x, 50),
            (x + 25, 75),
            color,
            -1
        )

        cv2.putText(
            legend,
            f"{level}: {label}",
            (x + 40, 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

    return np.vstack((image, legend))