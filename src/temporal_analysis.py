from pathlib import Path

import pandas as pd


REPORT_PATH = Path("outputs/video_density_report.csv")


def load_video_report():

    if not REPORT_PATH.exists():
        raise FileNotFoundError(
            "Video density report could not be found."
        )

    df = pd.read_csv(REPORT_PATH)

    if df.empty:
        raise ValueError("Video density report is empty.")

    return df


def calculate_people_statistics(df):

    peak_index = df["people_count"].idxmax()

    return {
        "average_count": df["people_count"].mean(),
        "maximum_count": int(df["people_count"].max()),
        "minimum_count": int(df["people_count"].min()),
        "standard_deviation": df["people_count"].std(ddof=0),
        "peak_time": df.loc[peak_index, "timestamp"]
    }


def calculate_zone_statistics(df):

    zone_columns = [
        column for column in df.columns
        if column.startswith("zone_")
    ]

    average_zone_counts = df[zone_columns].mean()

    return {
        "average_zone_counts": average_zone_counts,
        "busiest_zone": average_zone_counts.idxmax(),
        "least_busy_zone": average_zone_counts.idxmin()
    }


def calculate_flow_statistics(df):

    total_in = int(df["in_count"].iloc[-1])
    total_out = int(df["out_count"].iloc[-1])

    total_crossings = total_in + total_out
    net_flow = total_in - total_out

    if len(df) > 1:

        frame_interval = df["timestamp"].diff().median()

        duration = (
            df["timestamp"].iloc[-1]
            - df["timestamp"].iloc[0]
            + frame_interval
        )

    else:
        duration = 0

    flow_rate = (
        total_crossings / duration
        if duration > 0
        else 0
    )

    return {
        "total_in": total_in,
        "total_out": total_out,
        "total_crossings": total_crossings,
        "net_flow": net_flow,
        "duration": duration,
        "flow_rate": flow_rate
    }


def analyze_video_report():

    df = load_video_report()

    people_stats = calculate_people_statistics(df)
    zone_stats = calculate_zone_statistics(df)
    flow_stats = calculate_flow_statistics(df)

    print("\n--- TEMPORAL DENSITY ANALYSIS ---")

    print("Total Frames:", len(df))

    print(
        f"Average People Count: "
        f"{people_stats['average_count']:.2f}"
    )

    print("Maximum People Count:",
          people_stats["maximum_count"])

    print("Minimum People Count:",
          people_stats["minimum_count"])

    print(
        f"Standard Deviation: "
        f"{people_stats['standard_deviation']:.2f}"
    )

    print(
        f"Peak Time: "
        f"{people_stats['peak_time']:.2f} seconds"
    )

    print("\n--- REGIONAL DENSITY ANALYSIS ---")

    for zone, average in zone_stats[
        "average_zone_counts"
    ].items():

        print(f"{zone}: {average:.2f}")

    print("Busiest Zone:", zone_stats["busiest_zone"])

    print("Least Busy Zone:",
          zone_stats["least_busy_zone"])

    print("\n--- CROWD FLOW ANALYSIS ---")

    print("Total IN:", flow_stats["total_in"])
    print("Total OUT:", flow_stats["total_out"])

    print("Total Crossings:",
          flow_stats["total_crossings"])

    print("Net Flow:", flow_stats["net_flow"])

    print(
        f"Video Duration: "
        f"{flow_stats['duration']:.2f} seconds"
    )

    print(
        f"Flow Rate: "
        f"{flow_stats['flow_rate']:.2f} crossings/second"
    )


if __name__ == "__main__":
    analyze_video_report()