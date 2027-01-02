import cv2
from pathlib import Path

from src.config import VIDEO_PATH


OUTPUT_DIR = Path("data/video_evaluation")

FRAME_TIMES = [1, 4, 8]


def extract_frames():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise ValueError("Video could not be opened.")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            raise ValueError("Invalid video FPS.")

        frame_count = 0
        saved_count = 0

        target_frames = {
            int(second * fps): second
            for second in FRAME_TIMES
        }

        while frame_count <= max(target_frames):

            ret, frame = cap.read()

            if not ret:
                break

            if frame_count in target_frames:

                second = target_frames[frame_count]

                output_path = (
                    OUTPUT_DIR / f"frame_{second}s.jpg"
                )

                saved = cv2.imwrite(
                    str(output_path),
                    frame
                )

                if saved:
                    saved_count += 1
                    print(f"Frame saved: {output_path}")
                else:
                    print(f"Could not save: {output_path}")

            frame_count += 1

        print(f"Total saved frames: {saved_count}")

    finally:
        cap.release()


if __name__ == "__main__":
    extract_frames()