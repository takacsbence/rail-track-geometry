from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.io.gnss_logger_reader import (
    GnssLoggerReader,
)

from src.processing.trajectory_builder import (
    TrajectoryBuilder,
)

from src.geometry.curvature import (
    estimate_curvature_polynomial,
)

from src.processing.curvature_segmentation import (
    segment_curvature,
)

from src.fitting.initial_fit import (
    fit_initial_alignment,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "data" / "raw" / "gnss_log_2026_05_29_16_00_11.txt"

OUTPUT_DIR = PROJECT_ROOT / "data" / "results"

SEGMENT_ID = 0


def main():

    # Load observations
    reader = GnssLoggerReader(DATA_FILE)
    data = reader.read()

    # Build trajectory
    builder = TrajectoryBuilder(
        max_accuracy=0.20,
        max_time_gap=5.0,
        max_distance_gap=30.0,
    )

    trajectory = builder.build(data["Fix"])

    # Estimate curvature
    profile = estimate_curvature_polynomial(
        trajectory=trajectory,
        segment_id=SEGMENT_ID,
        window_length=50.0,
        step=5.0,
        min_points=5,
    )

    # Segment curvature profile
    segments = segment_curvature(
        profile,
        straight_threshold=0.0005,
        min_segment_length=40.0,
        penalty=0.00005,
        max_gap_length=30.0,
    )

    print()
    print("Detected geometric segments")
    print("---------------------------")

    for i, segment in enumerate(segments):

        print(
            f"{i:3d} "
            f"{segment.start_distance:8.1f} - "
            f"{segment.end_distance:8.1f} m "
            f"{segment.segment_type:12s} "
            f"k={segment.mean_curvature:+.6f} 1/m "
            f"R={segment.radius:8.1f} m "
            f"std={segment.std_curvature:.6f}"
        )

    print()
    print(f"Total segments: {len(segments)}")

    print()
    print("Segmentation summary")
    print("--------------------")

    types = {}

    for segment in segments:
        types[segment.segment_type] = (
                types.get(segment.segment_type, 0) + 1
        )

    for segment_type, count in sorted(types.items()):
        print(f"{segment_type:12s}: {count}")

    lengths = np.array([
        segment.length
        for segment in segments
    ])

    if len(lengths) > 0:
        print(f"Minimum length: {lengths.min():.1f} m")
        print(f"Median length: {np.median(lengths):.1f} m")
        print(f"Maximum length: {lengths.max():.1f} m")

    fitted_elements = fit_initial_alignment(
        trajectory=trajectory,
        segments=segments,
        segment_id=SEGMENT_ID,
        min_points=5,
    )

    print()
    print("Initial geometric fitting")
    print("-------------------------")

    for i, element in enumerate(fitted_elements):
        segment = element.segment

        print(
            f"{i:3d} "
            f"{segment.start_distance:8.1f}-"
            f"{segment.end_distance:8.1f} m "
            f"{segment.segment_type:10s} "
            f"points={element.point_count:3d} "
            f"RMS={element.rms * 100:7.2f} cm "
            f"MAX={element.max_residual * 100:7.2f} cm"
        )

    print()
    print(f"Successfully fitted elements: {len(fitted_elements)}")

    # Plot segmentation
    fig, ax = plt.subplots(
        figsize=(15, 6),
    )

    ax.plot(
        profile.distance,
        profile.curvature,
        color="black",
        linewidth=0.8,
        label="Estimated curvature",
    )

    colors = {
        "line": "tab:green",
        "left_arc": "tab:blue",
        "right_arc": "tab:red",
        "transition": "tab:orange",
    }

    for segment in segments:

        ax.axvspan(
            segment.start_distance,
            segment.end_distance,
            color=colors[segment.segment_type],
            alpha=0.20,
        )

        ax.hlines(
            segment.mean_curvature,
            segment.start_distance,
            segment.end_distance,
            colors=colors[segment.segment_type],
            linewidth=2.0,
        )

    ax.axhline(
        0.0,
        color="gray",
        linewidth=0.5,
    )

    ax.set_xlabel("Distance along trajectory [m]")
    ax.set_ylabel("Curvature [1/m]")

    ax.set_title("Initial railway geometry segmentation")

    ax.grid(True)

    plt.tight_layout()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        OUTPUT_DIR
        / f"curvature_segmentation_segment_{SEGMENT_ID}.png"
    )

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    print(f"Figure saved to: {output_file}")

    plt.show()


if __name__ == "__main__":
    main()