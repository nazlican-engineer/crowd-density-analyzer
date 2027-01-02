import cv2
import time 
from pathlib import Path
from src.reporting import save_video_density_report
from src.tracking import (
    create_track_history,
    update_track_history
)


from src.config import (
    VIDEO_PATH,
    VIDEO_DURATION,
    GRID_ROWS,
    GRID_COLS,
    MODEL_PATH,
    IMAGE_SIZE,
    CONFIDENCE_THRESHOLD,
    NMS_IOU_THRESHOLD
)


from src.detector import load_model, track_people

from src.visualization import (
    draw_detections,
    draw_people_count,
    draw_density_overlay,
    draw_people_centers,
    draw_grid,
    draw_grid_counts,
    draw_density_legend,
    draw_motion,
    draw_crossing_line
)

from src.density import (
    calculate_people_centers,
    calculate_grid_counts
)

from src.line_crossing import (
    create_crossing_state,
    calculate_line_position,
    update_line_crossing
)


def process_video():

    print("\n--- MODEL CONFIGURATION ---")

    print("Model:", MODEL_PATH)
    print("Image Size:", IMAGE_SIZE)
    print("Confidence Threshold:", CONFIDENCE_THRESHOLD)
    print("NMS IoU Threshold:", NMS_IOU_THRESHOLD)

    print("---------------------------\n")

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("Video could not be opened.")
        return

    # Get video information
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print("Video FPS:", fps)
    print("Total Frames:", total_frames)

    max_frames = int(fps * VIDEO_DURATION)
    frame_count = 0

    # Load the model
    model = load_model()

    cv2.namedWindow(
        "Crowd Density - Video",
        cv2.WINDOW_AUTOSIZE
    )


    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "crowd_density_video.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    video_writer = None
    video_records = []
    track_history = create_track_history()
    crossing_state = create_crossing_state()

    start_time = time.perf_counter()
    while frame_count < max_frames:

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        boxes = track_people(model, frame)

        people_count = len(boxes)

        if boxes.id is not None:
         track_ids = boxes.id.int().cpu().tolist()
        else:
         track_ids = []


        # Get bounding box coordinates
        box_coordinates = boxes.xyxy.cpu().numpy()

        # Calculate people centers
        centers = calculate_people_centers(
            box_coordinates
        )


        if track_ids:
           update_track_history(
           track_history,
           track_ids,
           centers
        )

        line_y = calculate_line_position(frame)

        update_line_crossing(
            crossing_state,
            track_ids,
            centers,
            line_y
        )
        

        # Calculate regional people counts
        grid_counts = calculate_grid_counts(
            frame,
            centers,
            GRID_ROWS,
            GRID_COLS
        )

        timestamp = (frame_count - 1) / fps

        record = {
            "frame": frame_count,
            "timestamp": round(timestamp, 3),
            "people_count": people_count,
            "in_count": crossing_state["in_count"],
            "out_count": crossing_state["out_count"]
        }

        for row in range(GRID_ROWS):

            for col in range(GRID_COLS):

                zone = row * GRID_COLS + col + 1

                record[f"zone_{zone}"] = int(
                    grid_counts[row, col]
                )

        video_records.append(record)

        # Draw density overlay
        annotated_frame = draw_density_overlay(
            frame,
            grid_counts
        )

        annotated_frame = draw_motion(
        annotated_frame,
        track_history,
        track_ids)

        # Draw bounding boxes
        annotated_frame = draw_detections(
            annotated_frame,
            boxes
        )

        # Draw people centers
        annotated_frame = draw_people_centers(
            annotated_frame,
            centers
        )

        # Draw grid lines
        annotated_frame = draw_grid(
            annotated_frame,
            GRID_ROWS,
            GRID_COLS
        )

        # Draw regional density information
        annotated_frame = draw_grid_counts(
            annotated_frame,
            grid_counts
        )

        annotated_frame = draw_crossing_line(
            annotated_frame,
            line_y,
            crossing_state
        )

        # Draw total people count
        annotated_frame = draw_people_count(
            annotated_frame,
            people_count
        )

        # Draw density legend
        annotated_frame = draw_density_legend(
            annotated_frame
        )

        if video_writer is None:

            height, width = annotated_frame.shape[:2]

            video_writer = cv2.VideoWriter(
                str(output_path),
                fourcc,
                fps,
                (width, height)
            )

            if not video_writer.isOpened():
                print("Video writer could not be opened.")
                break

        video_writer.write(annotated_frame)

        # Resize the display while preserving aspect ratio
        height, width = annotated_frame.shape[:2]

        display_height = 720

        display_width = int(
            width * display_height / height
        )

        display_frame = cv2.resize(
            annotated_frame,
            (display_width, display_height),
            interpolation=cv2.INTER_AREA
        )

        cv2.imshow("Crowd Density - Video", display_frame)

        key = cv2.waitKey(1) & 0xFF

        # Pause and resume video processing
        if key == ord(" "):
            print("Video paused. Press SPACE to resume.")

            pause_start = time.perf_counter()

            while True:
                key = cv2.waitKey(0) & 0xFF

                if key == ord(" "):
                    print("Video resumed.")
                    break

                if key == ord("q"):
                    break

            start_time += time.perf_counter() - pause_start

        # Stop video processing
        if key == ord("q"):
            break

    elapsed_time = time.perf_counter() - start_time

    processing_fps = (
        frame_count / elapsed_time
        if elapsed_time > 0
        else 0
    )

    print("Processed Frames:", frame_count)
    print(f"Processing Time: {elapsed_time:.2f} seconds")
    print(f"Processing FPS: {processing_fps:.2f}")

    print("\n--- LINE CROSSING SUMMARY ---")

    print("Total IN:", crossing_state["in_count"])
    print("Total OUT:", crossing_state["out_count"])

    print(
        "Total Crossings:",
          crossing_state["in_count"]
        + crossing_state["out_count"]
    )


    if video_writer is not None:
        video_saved = video_writer.isOpened()
        video_writer.release()

        if video_saved:
            print(f"Video output: {output_path}")

    cap.release()

    cv2.destroyAllWindows()

    report_path = save_video_density_report(
        video_records
    )

    if report_path is not None:
        print(f"Video density report: {report_path}")
        print("Total CSV Records:", len(video_records))

if __name__ == "__main__":
    process_video()