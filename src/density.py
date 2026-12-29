import numpy as np
from src.config import (
    LOW_DENSITY_MAX,
    MEDIUM_DENSITY_MAX
)
def calculate_box_center(box):

    x1, y1, x2, y2 = box

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    return float(center_x), float(center_y)

def calculate_people_centers(boxes):

    centers = []

    for box in boxes:

        center = calculate_box_center(box)

        centers.append(center)

    return centers

def calculate_grid_size(image, rows, cols):

    height, width = image.shape[:2]

    cell_width = width / cols
    cell_height = height / rows

    return cell_width, cell_height

def get_grid_position(center, cell_width, cell_height):

    center_x, center_y = center

    col = int(center_x / cell_width)
    row = int(center_y / cell_height)

    return row, col


def calculate_grid_counts(image, centers, rows, cols):

    cell_width, cell_height = calculate_grid_size(
        image, rows, cols
    )

    grid_counts = np.zeros((rows, cols), dtype=int)

    for center in centers:

        row, col = get_grid_position(
            center, cell_width, cell_height
        )

        if 0 <= row < rows and 0 <= col < cols:

            grid_counts[row, col] += 1

    return grid_counts

def get_density_level(count):

    if count == 0:
        return "EMPTY"

    elif count <= LOW_DENSITY_MAX:
        return "LOW"

    elif count <= MEDIUM_DENSITY_MAX:
        return "MEDIUM"

    else:
        return "HIGH"