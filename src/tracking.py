from collections import defaultdict, deque

from src.config import TRACK_HISTORY_LENGTH


def create_track_history():

    return defaultdict(
        lambda: deque(maxlen=TRACK_HISTORY_LENGTH)
    )


def update_track_history(track_history, track_ids, centers):

    for track_id, center in zip(track_ids, centers):

        center_x, center_y = center

        track_history[track_id].append(
            (int(center_x), int(center_y))
        )

    return track_history