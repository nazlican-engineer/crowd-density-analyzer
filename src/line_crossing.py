from src.config import (
    LINE_POSITION_RATIO,
    LINE_CROSSING_MARGIN
)


def create_crossing_state():

    return {
        "last_sides": {},
        "in_count": 0,
        "out_count": 0
    }


def calculate_line_position(image):

    height = image.shape[0]

    return int(height * LINE_POSITION_RATIO)


def get_line_side(center_y, line_y):

    if center_y < line_y - LINE_CROSSING_MARGIN:
        return "above"

    if center_y > line_y + LINE_CROSSING_MARGIN:
        return "below"

    return None


def update_line_crossing(
    crossing_state,
    track_ids,
    centers,
    line_y
):

    last_sides = crossing_state["last_sides"]

    for track_id, center in zip(track_ids, centers):

        _, center_y = center

        current_side = get_line_side(
            center_y,
            line_y
        )

        if current_side is None:
            continue

        previous_side = last_sides.get(track_id)

        if previous_side == "above" and current_side == "below":

            crossing_state["in_count"] += 1

        elif previous_side == "below" and current_side == "above":

            crossing_state["out_count"] += 1

        last_sides[track_id] = current_side

    return crossing_state