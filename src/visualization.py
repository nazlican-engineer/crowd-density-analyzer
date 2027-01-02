import cv2
import numpy as np

from src.density import get_density_level

from src.config import (
    LINE_COLOR,
    LINE_THICKNESS
)

from src.config import (
    DENSITY_ALPHA,
    DENSITY_COLORS,
    LOW_DENSITY_MAX,
    MEDIUM_DENSITY_MAX,
    MOTION_DISPLAY_MODE,
    MOTION_LOOKBACK,
    MOTION_MIN_DISTANCE,
    MOTION_ARROW_LENGTH
)


FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
BACKGROUND = (35, 35, 35)


def get_visual_scale(image):

    height, width = image.shape[:2]

    return min(width / 1280, height / 720)


def fit_text_scale(text, max_width, font_scale, thickness):

    text_width = cv2.getTextSize(
        text,
        FONT,
        font_scale,
        thickness
    )[0][0]

    if text_width > max_width:

        font_scale *= max_width / text_width

    return font_scale


def draw_detections(image, boxes, show_confidence=False):

    annotated_image = image.copy()

    scale = get_visual_scale(image)

    thickness = max(1, round(2 * scale))
    font_scale = max(0.3, 0.45 * scale)

    for box in boxes:

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].tolist()
        )

        confidence = float(box.conf[0])

        color = (0, 255, 0)

        cv2.rectangle(
            annotated_image,
            (x1, y1),
            (x2, y2),
            color,
            thickness
        )

        label = ""

        if box.id is not None:

            track_id = int(box.id.item())

            label = f"ID: {track_id}"

        if show_confidence:

            label = f"{label} {confidence:.2f}".strip()

        if label:

            cv2.putText(
                annotated_image,
                label,
                (x1, max(10, y1 - 3)),
                FONT,
                font_scale,
                color,
                1,
                cv2.LINE_AA
            )

    return annotated_image


def draw_people_count(image, people_count):

    height, width = image.shape[:2]

    scale = get_visual_scale(image)

    panel_height = max(24, round(45 * scale))

    panel = np.full(
        (panel_height, width, 3),
        35,
        dtype=np.uint8
    )

    padding = max(4, round(15 * scale))

    text = f"CROWD DENSITY ANALYSIS | People Count: {people_count}"

    thickness = max(1, round(scale))

    font_scale = fit_text_scale(
        text,
        width - 2 * padding,
        0.65 * scale,
        thickness
    )

    text_height = cv2.getTextSize(
        text,
        FONT,
        font_scale,
        thickness
    )[0][1]

    cv2.putText(
        panel,
        text,
        (
            padding,
            (panel_height + text_height) // 2
        ),
        FONT,
        font_scale,
        WHITE,
        thickness,
        cv2.LINE_AA
    )

    return np.vstack((panel, image))


def draw_people_centers(image, centers):

    scale = get_visual_scale(image)

    radius = max(1, round(3 * scale))

    for center_x, center_y in centers:

        cv2.circle(
            image,
            (int(center_x), int(center_y)),
            radius,
            (0, 0, 255),
            -1
        )

    return image


def draw_grid(image, rows, cols):

    height, width = image.shape[:2]

    scale = get_visual_scale(image)

    thickness = max(1, round(scale))

    cell_width = width / cols
    cell_height = height / rows

    for col in range(1, cols):

        x = int(col * cell_width)

        cv2.line(
            image,
            (x, 0),
            (x, height - 1),
            WHITE,
            thickness
        )

    for row in range(1, rows):

        y = int(row * cell_height)

        cv2.line(
            image,
            (0, y),
            (width - 1, y),
            WHITE,
            thickness
        )

    return image


def draw_grid_counts(image, grid_counts):

    height, width = image.shape[:2]

    rows, cols = grid_counts.shape

    scale = get_visual_scale(image)

    cell_width = width / cols
    cell_height = height / rows

    padding = max(2, round(8 * scale))
    radius = max(1, round(4 * scale))
    thickness = max(1, round(scale))

    for row in range(rows):

        for col in range(cols):

            count = int(grid_counts[row, col])

            level = get_density_level(count)

            color = DENSITY_COLORS[level]

            text = f"{level}: {count}"

            x = int(col * cell_width) + padding
            y = int(row * cell_height) + padding

            text_offset = 2 * radius + 2 * padding

            max_text_width = max(
                1,
                int(cell_width)
                - text_offset
                - 3 * padding
            )

            font_scale = fit_text_scale(
                text,
                max_text_width,
                0.55 * scale,
                thickness
            )

            (text_width, text_height), baseline = (
                cv2.getTextSize(
                    text,
                    FONT,
                    font_scale,
                    thickness
                )
            )

            label_width = (
                text_offset + text_width + padding
            )

            label_height = max(
                text_height + baseline,
                2 * radius
            ) + 2 * padding

            cv2.rectangle(
                image,
                (x, y),
                (x + label_width, y + label_height),
                BACKGROUND,
                -1
            )

            cv2.circle(
                image,
                (
                    x + padding + radius,
                    y + label_height // 2
                ),
                radius,
                color,
                -1
            )

            cv2.putText(
                image,
                text,
                (
                    x + text_offset,
                    y + (label_height + text_height) // 2
                    - baseline // 2
                ),
                FONT,
                font_scale,
                WHITE,
                thickness,
                cv2.LINE_AA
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

    scale = get_visual_scale(image)

    legend_height = max(24, round(45 * scale))

    legend = np.full(
        (legend_height, width, 3),
        35,
        dtype=np.uint8
    )

    items = [
        ("EMPTY", "0"),
        ("LOW", f"1-{LOW_DENSITY_MAX}"),
        (
            "MEDIUM",
            f"{LOW_DENSITY_MAX + 1}-{MEDIUM_DENSITY_MAX}"
        ),
        ("HIGH", f"{MEDIUM_DENSITY_MAX + 1}+")
    ]

    item_width = width // len(items)

    padding = max(2, round(8 * scale))
    square_size = max(5, round(14 * scale))
    thickness = max(1, round(scale))

    for index, (level, label) in enumerate(items):

        x = index * item_width + padding

        y = (legend_height - square_size) // 2

        color = DENSITY_COLORS[level]

        cv2.rectangle(
            legend,
            (x, y),
            (x + square_size, y + square_size),
            color,
            -1
        )

        text = f"{level}: {label}"

        max_text_width = max(
            1,
            item_width - square_size - 3 * padding
        )

        font_scale = fit_text_scale(
            text,
            max_text_width,
            0.55 * scale,
            thickness
        )

        text_height = cv2.getTextSize(
            text,
            FONT,
            font_scale,
            thickness
        )[0][1]

        cv2.putText(
            legend,
            text,
            (
                x + square_size + padding,
                (legend_height + text_height) // 2
            ),
            FONT,
            font_scale,
            WHITE,
            thickness,
            cv2.LINE_AA
        )

    return np.vstack((image, legend))

def draw_trajectories(image, track_history, track_ids):

    scale = get_visual_scale(image)

    thickness = max(1, round(2 * scale))

    for track_id in track_ids:

        points = track_history.get(track_id)

        if points is None or len(points) < 2:
            continue

        points = np.array(
            points,
            dtype=np.int32
        ).reshape((-1, 1, 2))

        cv2.polylines(
            image,
            [points],
            isClosed=False,
            color=(255, 255, 0),
            thickness=thickness,
            lineType=cv2.LINE_AA
        )

    return image


def draw_motion_arrows(image, track_history, track_ids):

    scale = get_visual_scale(image)

    thickness = max(1, round(2 * scale))

    arrow_length = max(8, round(MOTION_ARROW_LENGTH * scale))

    for track_id in track_ids:

        points = track_history.get(track_id)

        if points is None or len(points) < MOTION_LOOKBACK:
            continue

        previous_x, previous_y = points[-MOTION_LOOKBACK]

        current_x, current_y = points[-1]

        dx = current_x - previous_x
        dy = current_y - previous_y

        distance = np.hypot(dx, dy)

        if distance < MOTION_MIN_DISTANCE:
            continue

        direction_x = dx / distance
        direction_y = dy / distance

        end_x = int(current_x + direction_x * arrow_length)
        end_y = int(current_y + direction_y * arrow_length)

        cv2.arrowedLine(
            image,
            (current_x, current_y),
            (end_x, end_y),
            color=(255, 255, 0),
            thickness=thickness,
            line_type=cv2.LINE_AA,
            tipLength=0.3
        )

    return image


def draw_motion(image, track_history, track_ids):

    if MOTION_DISPLAY_MODE == "trail":

        return draw_trajectories(
            image,
            track_history,
            track_ids
        )

    if MOTION_DISPLAY_MODE == "arrow":

        return draw_motion_arrows(
            image,
            track_history,
            track_ids
        )

    return image

def draw_crossing_line(image, line_y, crossing_state):

    height, width = image.shape[:2]

    scale = get_visual_scale(image)

    thickness = max(
        1,
        round(LINE_THICKNESS * scale)
    )

    cv2.line(
        image,
        (0, line_y),
        (width - 1, line_y),
        LINE_COLOR,
        thickness,
        cv2.LINE_AA
    )

    in_count = crossing_state["in_count"]
    out_count = crossing_state["out_count"]

    text = f"IN: {in_count} | OUT: {out_count}"

    font_scale = max(0.35, 0.8 * scale)
    text_thickness = max(1, round(2 * scale))
    text_y = max(15, line_y - 10)

    cv2.putText(
        image,
        text,
        (10, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (0, 0, 0),
        text_thickness + 2,
        cv2.LINE_AA
    )

    cv2.putText(
        image,
        text,
        (10, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        LINE_COLOR,
        text_thickness,
        cv2.LINE_AA
    )

    return image