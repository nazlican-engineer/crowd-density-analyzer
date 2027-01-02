from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import mplcursors

from src.config import GRID_ROWS, GRID_COLS

from src.temporal_analysis import (
    load_video_report,
    calculate_people_statistics,
    calculate_zone_statistics,
    calculate_flow_statistics
)


OUTPUT_DIR = Path("outputs/analytics")

plt.style.use("seaborn-v0_8-whitegrid")


def save_chart(fig, filename):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()

    output_path = OUTPUT_DIR / filename

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    print(f"Chart saved: {output_path}")


# 1. People Count Over Time
def plot_people_count(df):

    stats = calculate_people_statistics(df)

    fig, ax = plt.subplots(figsize=(12, 6))

    line, = ax.plot(
        df["timestamp"],
        df["people_count"],
        color="#2563EB",
        linewidth=2,
        label="People Count"
    )

    ax.axhline(
        stats["average_count"],
        color="#16A34A",
        linestyle="--",
        label=f"Average: {stats['average_count']:.2f}"
    )

    ax.scatter(
        stats["peak_time"],
        stats["maximum_count"],
        color="#DC2626",
        s=80,
        zorder=5,
        label=f"Peak: {stats['maximum_count']}"
    )

    ax.set_title(
        "People Count Over Time",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("People Count")

    ax.legend()

    mplcursors.cursor(line, hover=True)

    save_chart(fig, "people_count_over_time.png")

    return fig


# 2. Average Regional Density Heatmap
def plot_density_heatmap(df):

    stats = calculate_zone_statistics(df)

    zone_matrix = (
        stats["average_zone_counts"]
        .to_numpy()
        .reshape(GRID_ROWS, GRID_COLS)
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    heatmap = ax.imshow(
        zone_matrix,
        cmap="YlOrRd",
        vmin=0
    )

    for row in range(GRID_ROWS):

        for col in range(GRID_COLS):

            zone = row * GRID_COLS + col + 1

            value = zone_matrix[row, col]

            text_color = (
                "white"
                if heatmap.norm(value) > 0.65
                else "black"
            )

            ax.text(
                col,
                row,
                f"Zone {zone}\n{value:.2f}",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color=text_color
            )

    fig.colorbar(
        heatmap,
        ax=ax,
        label="Average People Count"
    )

    ax.set_title(
        "Average Regional Density",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xticks([])
    ax.set_yticks([])

    save_chart(fig, "average_density_heatmap.png")

    return fig


# 3. Regional Density Comparison
def plot_regional_comparison(df):

    stats = calculate_zone_statistics(df)

    averages = stats["average_zone_counts"]

    colors = [
        "#DC2626"
        if zone == stats["busiest_zone"]
        else "#2563EB"
        for zone in averages.index
    ]

    fig, ax = plt.subplots(figsize=(12, 6))

    bars = ax.bar(
        averages.index,
        averages.values,
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=4
    )

    ax.set_ylim(0, max(averages.max() * 1.15, 1))

    ax.set_title(
        "Regional Density Comparison",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Zone")
    ax.set_ylabel("Average People Count")

    mplcursors.cursor(bars, hover=True)

    save_chart(fig, "regional_density_comparison.png")

    return fig


# 4. Zone Density Over Time
def plot_zone_density_over_time(df):

    zone_columns = [
        column for column in df.columns
        if column.startswith("zone_")
    ]

    fig, ax = plt.subplots(figsize=(13, 7))

    for zone in zone_columns:

        ax.plot(
            df["timestamp"],
            df[zone],
            linewidth=1.6,
            label=zone
        )

    ax.set_title(
        "Zone Density Over Time",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("People Count")

    ax.legend(ncol=3)

    mplcursors.cursor(ax.lines, hover=True)

    save_chart(fig, "zone_density_over_time.png")

    return fig


# 5. Cumulative IN / OUT
def plot_cumulative_crossings(df):

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.step(
        df["timestamp"],
        df["in_count"],
        where="post",
        color="#16A34A",
        linewidth=2.5,
        label="IN"
    )

    ax.step(
        df["timestamp"],
        df["out_count"],
        where="post",
        color="#2563EB",
        linewidth=2.5,
        label="OUT"
    )

    ax.set_title(
        "Cumulative IN / OUT Crossings",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Cumulative Crossings")

    ax.legend()

    mplcursors.cursor(ax.lines, hover=True)

    save_chart(fig, "cumulative_crossings.png")

    return fig


# 6. Crossing Flow Rate Over Time
def plot_flow_rate(df):

    stats = calculate_flow_statistics(df)

    duration = stats["duration"]

    crossing_events = (
        df["in_count"].diff().fillna(df["in_count"].iloc[0])
        + df["out_count"].diff().fillna(df["out_count"].iloc[0])
    )

    second_bins = np.floor(
        df["timestamp"]
    ).astype(int)

    crossings_per_second = (
        crossing_events
        .groupby(second_bins)
        .sum()
    )

    seconds = np.arange(
        int(np.ceil(duration))
    )

    crossings_per_second = (
        crossings_per_second
        .reindex(seconds, fill_value=0)
    )

    interval_lengths = np.minimum(
        1.0,
        duration - seconds
    )

    flow_rates = (
        crossings_per_second.to_numpy()
        / interval_lengths
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    bars = ax.bar(
        seconds,
        flow_rates,
        width=interval_lengths * 0.85,
        align="edge",
        color="#0D9488"
    )

    ax.axhline(
        stats["flow_rate"],
        color="#DC2626",
        linestyle="--",
        label=f"Average: {stats['flow_rate']:.2f}"
    )

    ax.set_title(
        "Crossing Flow Rate Over Time",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Crossings / Second")

    ax.legend()

    mplcursors.cursor(bars, hover=True)

    save_chart(fig, "crossing_flow_rate.png")

    return fig


def generate_analytics_charts():

    df = load_video_report()

    print("\n--- GENERATING ANALYTICS CHARTS ---\n")

    plot_people_count(df)

    plot_density_heatmap(df)

    plot_regional_comparison(df)

    plot_zone_density_over_time(df)

    plot_cumulative_crossings(df)

    plot_flow_rate(df)

    print("\nAll analytics charts generated successfully.")

    plt.show()


if __name__ == "__main__":
    generate_analytics_charts()