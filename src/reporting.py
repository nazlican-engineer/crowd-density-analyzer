import csv

from pathlib import Path
from src.density import get_density_level


def save_density_report(grid_counts):

    output_dir = Path("outputs")

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "density_report.csv"

    rows, cols = grid_counts.shape

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "zone",
            "row",
            "column",
            "people_count",
            "density_level"
        ])

        for row in range(rows):

            for col in range(cols):

                count = int(grid_counts[row, col])

                zone = row * cols + col + 1

                level = get_density_level(count)

                writer.writerow([
                    zone,
                    row,
                    col,
                    count,
                    level
                ])

    return output_path


def save_video_density_report(video_records):

    output_dir = Path("outputs")

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "video_density_report.csv"

    if not video_records:
        return None

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=video_records[0].keys()
        )

        writer.writeheader()

        writer.writerows(video_records)

    return output_path