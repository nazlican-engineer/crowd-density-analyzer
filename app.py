from pathlib import Path

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

from src.config import (
    MODEL_PATH,
    IMAGE_SIZE,
    CONFIDENCE_THRESHOLD,
    NMS_IOU_THRESHOLD,
    GRID_ROWS,
    GRID_COLS
)

from src.temporal_analysis import (
    load_video_report,
    calculate_people_statistics,
    calculate_zone_statistics,
    calculate_flow_statistics
)


# Page configuration
st.set_page_config(
    page_title="Crowd Density and Flow Analysis System",
    page_icon="📊",
    layout="wide"
)


VIDEO_PATH = Path("outputs/crowd_density_web.mp4")


# Dashboard styling
st.markdown("""
<style>
.block-container {padding-top: 1.8rem; padding-bottom: 1rem; max-width: 1500px;}
[data-testid="stMainBlockContainer"] h1 {font-size: 2rem; line-height: 1.2;}
[data-testid="stMainBlockContainer"] h2 {font-size: 1.5rem;}
[data-testid="stMainBlockContainer"] h3 {font-size: 1.35rem;}
[data-testid="stSidebar"] {width: 280px; min-width: 260px;}
[data-testid="stSidebar"] h2 {font-size: 1.15rem;}
[data-testid="stSidebar"] h3 {font-size: 1rem;}
[data-testid="stMetric"] {background: #1E293B; border: 1px solid #334155; border-radius: 10px; padding: 10px 12px;}
[data-testid="stMetricValue"] {color: #38BDF8; font-size: 1.5rem;}
[data-testid="stMetricLabel"] {font-size: .85rem;}
[data-testid="stVerticalBlock"] {gap: .7rem;}
hr {margin: .8rem 0 !important;}
</style>
""", unsafe_allow_html=True)


def show_chart(fig, height=340, key=None):
    fig.update_layout(
        template="plotly_dark", height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#CBD5E1"),
        margin=dict(l=35, r=20, t=35, b=40),
        legend=dict(orientation="h", y=1.02, x=0),
    )
    fig.update_xaxes(gridcolor="#334155")
    fig.update_yaxes(gridcolor="#334155")
    st.plotly_chart(fig, width="stretch", key=key)


def make_heatmap(averages):
    labels = np.array([f"Zone {i+1}" for i in range(GRID_ROWS * GRID_COLS)])
    fig = go.Figure(go.Heatmap(
        z=averages.to_numpy().reshape(GRID_ROWS, GRID_COLS),
        text=labels.reshape(GRID_ROWS, GRID_COLS),
        texttemplate="%{text}<br>%{z:.2f}", colorscale="YlOrRd", zmin=0,
        colorbar=dict(title="People", thickness=12),
        hovertemplate="%{text}<br>Average: %{z:.2f}<extra></extra>"
    ))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, autorange="reversed", scaleanchor="x")
    return fig


# Dashboard header
st.title("Crowd Density and Flow Analysis System")

st.caption(
    "AI-powered crowd detection, tracking, "
    "density estimation and flow analytics"
)

st.divider()


# Load analysis data
try:
    df = load_video_report()

    people_stats = calculate_people_statistics(df)
    zone_stats = calculate_zone_statistics(df)
    flow_stats = calculate_flow_statistics(df)

except (FileNotFoundError, ValueError, KeyError) as error:

    st.error(f"Analysis data could not be loaded: {error}")

    st.info(
        "Run python -m src.video "
        "to generate the analysis report."
    )

    st.stop()


# Sidebar
with st.sidebar:

    st.header("System Information")

    st.subheader("Model Configuration")

    st.caption("Current configuration; must match the analyzed video.")
    st.write("**Model:**", MODEL_PATH)
    st.write("**Tracker:** ByteTrack")
    st.write("**Image Size:**", IMAGE_SIZE)
    st.write("**Confidence:**", CONFIDENCE_THRESHOLD)
    st.write("**NMS IoU:**", NMS_IOU_THRESHOLD)

    st.divider()

    st.subheader("Analysis Configuration")

    st.write(
        "**Grid:**",
        f"{GRID_ROWS} × {GRID_COLS}"
    )

    st.write("**Total Frames:**", len(df))

    st.write(
        "**Video Duration:**",
        f"{flow_stats['duration']:.2f} seconds"
    )

    st.divider()

    st.caption("Computer Vision & Crowd Analytics")


# Main metrics
col1, col2, col3, col4, col5, col6 = st.columns(6)

col1.metric(
    "Average People",
    f"{people_stats['average_count']:.2f}"
)

col2.metric(
    "Peak People",
    people_stats["maximum_count"]
)

col3.metric(
    "Total IN",
    flow_stats["total_in"]
)

col4.metric(
    "Total OUT",
    flow_stats["total_out"]
)

col5.metric(
    "Total Crossings",
    flow_stats["total_crossings"]
)

col6.metric(
    "Flow Rate (crossings/s)",
    f"{flow_stats['flow_rate']:.2f}"
)

st.divider()


# Dashboard navigation
overview_tab, density_tab, flow_tab, reports_tab = st.tabs([
    "Overview",
    "Density Analysis",
    "Flow Analysis",
    "Reports"
])


# Overview
with overview_tab:

    video_col, heatmap_col = st.columns([3, 2], gap="medium")
    with video_col:
        with st.container(border=True):
            st.subheader("Processed Video")
            if VIDEO_PATH.exists():
                st.video(str(VIDEO_PATH))
            else:
                st.warning("Web-compatible video could not be found.")
            st.caption(f"{len(df)} frames · {flow_stats['duration']:.2f} seconds")
    with heatmap_col:
        with st.container(border=True):
            st.subheader("Regional Heatmap")
            show_chart(make_heatmap(zone_stats["average_zone_counts"]), 300, "overview_heatmap")
            st.caption(f"Busiest: {zone_stats['busiest_zone'].replace('_', ' ').title()}")

    st.subheader("People Count Over Time")

    fig = px.line(
        df,
        x="timestamp",
        y="people_count",
        labels={
            "timestamp": "Time (seconds)",
            "people_count": "People Count"
        }
    )

    fig.update_traces(
        line_color="#38BDF8",
        line_width=2
    )

    fig.add_hline(
        y=people_stats["average_count"],
        line_dash="dash",
        line_color="#4ADE80",
        annotation_text=(
            f"Average: "
            f"{people_stats['average_count']:.2f}"
        )
    )

    fig.add_scatter(
        x=[people_stats["peak_time"]],
        y=[people_stats["maximum_count"]],
        mode="markers",
        marker=dict(
            color="#FB7185",
            size=12
        ),
        name="Peak"
    )

    show_chart(fig)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Minimum People",
        people_stats["minimum_count"]
    )

    col2.metric(
        "Standard Deviation",
        f"{people_stats['standard_deviation']:.2f}"
    )

    col3.metric(
        "Peak Time",
        f"{people_stats['peak_time']:.2f} s"
    )


# Density analysis
with density_tab:

    st.subheader("Regional Density Analysis")
    st.caption("Average detected people per image-grid cell; not people per square meter.")

    averages = zone_stats["average_zone_counts"]

    col1, col2 = st.columns(2)

    col1.metric(
        "Busiest Zone",
        zone_stats["busiest_zone"].replace("_", " ").title()
    )

    col2.metric(
        "Least Busy Zone",
        zone_stats["least_busy_zone"].replace("_", " ").title()
    )

    left, right = st.columns(2)

    with left:

        st.markdown("#### Average Density Heatmap")

        show_chart(make_heatmap(averages), 340, "density_heatmap")

    with right:

        st.markdown("#### Regional Density Comparison")

        colors = [
            "#FB7185"
            if zone == zone_stats["busiest_zone"]
            else "#38BDF8"
            for zone in averages.index
        ]

        fig = go.Figure(
            data=go.Bar(
                x=[zone.replace("_", " ").title() for zone in averages.index],
                y=averages.values,
                marker_color=colors,
                text=averages.values,
                texttemplate="%{text:.2f}",
                textposition="outside"
            )
        )

        fig.update_layout(
            xaxis_title="Zone",
            yaxis_title="Average People Count",
            height=400
        )

        show_chart(fig)

    st.divider()

    st.subheader("Zone Density Over Time")

    zone_columns = [
        column for column in df.columns
        if column.startswith("zone_")
    ]

    selected_zones = st.multiselect(
        "Select zones to analyze",
        options=zone_columns,
        default=zone_columns[:3],
        format_func=lambda zone: zone.replace("_", " ").title()
    )

    if selected_zones:

        fig = px.line(
            df,
            x="timestamp",
            y=selected_zones,
            labels={
                "timestamp": "Time (seconds)",
                "value": "People Count",
                "variable": "Zone"
            }
        )

        fig.for_each_trace(lambda trace: trace.update(name=trace.name.replace("_", " ").title()))
        show_chart(fig)

    else:

        st.info("Select at least one zone.")


# Flow analysis
with flow_tab:

    st.subheader("Crowd Flow Analysis")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total IN",
        flow_stats["total_in"]
    )

    col2.metric(
        "Total OUT",
        flow_stats["total_out"]
    )

    col3.metric(
        "Net Flow",
        f"{flow_stats['net_flow']:+d}"
    )

    col4.metric(
        "Total Crossings",
        flow_stats["total_crossings"]
    )

    st.caption(
        "IN and OUT represent directional virtual-line "
        "crossings, not unique individuals."
    )

    st.divider()

    st.subheader("Cumulative IN / OUT Crossings")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["in_count"],
            mode="lines",
            line_shape="hv",
            line=dict(
                color="#4ADE80",
                width=3
            ),
            name="IN"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["out_count"],
            mode="lines",
            line_shape="hv",
            line=dict(
                color="#38BDF8",
                width=3
            ),
            name="OUT"
        )
    )

    fig.update_layout(
        xaxis_title="Time (seconds)",
        yaxis_title="Cumulative Crossings"
    )

    show_chart(fig)

    st.subheader("Crossing Flow Rate Over Time")

    duration = flow_stats["duration"]

    if duration > 0:

        crossing_events = (
            df["in_count"].diff().fillna(df["in_count"].iloc[0])
            + df["out_count"].diff().fillna(df["out_count"].iloc[0])
        )

        second_bins = np.floor(
            df["timestamp"]
        ).astype(int)

        seconds = np.arange(
            int(np.ceil(duration))
        )

        crossings_per_second = (
            crossing_events
            .groupby(second_bins)
            .sum()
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

        fig = go.Figure(
            data=go.Bar(
                x=seconds + interval_lengths / 2,
                y=flow_rates,
                width=interval_lengths * 0.85,
                marker_color="#2DD4BF",
                customdata=seconds,
                hovertemplate=(
                    "Interval start: %{customdata} s<br>"
                    "Flow rate: %{y:.2f}"
                    "<extra></extra>"
                )
            )
        )

        fig.add_hline(
            y=flow_stats["flow_rate"],
            line_dash="dash",
            line_color="#FB7185",
            annotation_text=(
                f"Average: {flow_stats['flow_rate']:.2f}"
            )
        )

        fig.update_layout(
            xaxis_title="Time (seconds)",
            yaxis_title="Crossings / Second"
        )

        show_chart(fig)

    else:

        st.info("Insufficient data to calculate flow rate.")


# Reports
with reports_tab:

    st.subheader("Video Density Report")

    st.write(f"Total records: {len(df)}")

    st.dataframe(
        df,
        width="stretch",
        hide_index=True
    )

    st.download_button(
        label="Download CSV Report",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="video_density_report.csv",
        mime="text/csv"
    )

    st.divider()

    st.subheader("Processed Video Export")

    if VIDEO_PATH.exists():

        st.download_button(
            label="Download Processed Video",
            data=VIDEO_PATH.read_bytes(),
            file_name="crowd_density_web.mp4",
            mime="video/mp4"
        )


# Footer
st.divider()

st.caption(
    "Crowd Density and Flow Analysis System | "
    "YOLO11 • ByteTrack • OpenCV • Streamlit • Plotly"
)