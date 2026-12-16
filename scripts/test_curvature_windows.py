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


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "gnss_log_2026_05_29_16_00_11.txt"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "results"

SEGMENT_ID = 0

WINDOW_LENGTHS = [30.0, 50.0, 100.0]

STEP = 5.0
MIN_POINTS = 5


def main():

    # Load GNSS Logger observations
    reader = GnssLoggerReader(DATA_FILE)
    data = reader.read()

    # Build trajectory
    builder = TrajectoryBuilder(
        max_accuracy=0.20,
        max_time_gap=5.0,
        max_distance_gap=30.0,
    )

    trajectory = builder.build(data["Fix"])

    segment = trajectory.get_segment(SEGMENT_ID)

    print()
    print("Trajectory segment")
    print("------------------")
    print(f"Segment: {SEGMENT_ID}")
    print(f"Points: {segment.size}")
    print(f"Length: {segment.length:.2f} m")

    # Estimate curvature for different window lengths
    profiles = {}

    for window_length in WINDOW_LENGTHS:

        profile = estimate_curvature_polynomial(
            trajectory=trajectory,
            segment_id=SEGMENT_ID,
            window_length=window_length,
            step=STEP,
            min_points=MIN_POINTS,
        )

        profiles[window_length] = profile

        valid = np.isfinite(profile.curvature)

        print()
        print(f"Window length: {window_length:.0f} m")
        print("--------------------------")

        print(f"Windows: {len(profile.distance)}")
        print(f"Valid estimates: {np.sum(valid)}")

        if np.any(valid):

            print(
                f"Minimum curvature: "
                f"{np.min(profile.curvature[valid]):.6f} 1/m"
            )

            print(
                f"Maximum curvature: "
                f"{np.max(profile.curvature[valid]):.6f} 1/m"
            )

            print(
                f"Median RMS: "
                f"{np.nanmedian(profile.rms[valid]) * 100:.2f} cm"
            )

            print(
                f"95th percentile RMS: "
                f"{np.nanpercentile(profile.rms[valid], 95) * 100:.2f} cm"
            )

    # Create comparison plots
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(15, 9),
        sharex=True,
    )

    colors = {
        30.0: "tab:blue",
        50.0: "tab:orange",
        100.0: "tab:green",
    }

    # Curvature profiles
    for window_length, profile in profiles.items():

        axes[0].plot(
            profile.distance,
            profile.curvature,
            label=f"{window_length:.0f} m",
            color=colors[window_length],
            linewidth=1.0,
            alpha=0.85,
        )

    axes[0].axhline(
        0.0,
        color="black",
        linewidth=0.6,
    )

    axes[0].set_ylabel("Curvature [1/m]")
    axes[0].set_title(
        "Local curvature estimation - window length comparison"
    )
    axes[0].legend(title="Window length")
    axes[0].grid(True)

    # Fitting RMS
    for window_length, profile in profiles.items():

        axes[1].plot(
            profile.distance,
            profile.rms * 100.0,
            label=f"{window_length:.0f} m",
            color=colors[window_length],
            linewidth=1.0,
            alpha=0.85,
        )

    axes[1].set_ylabel("Polynomial fit RMS [cm]")
    axes[1].set_xlabel("Distance along trajectory [m]")
    axes[1].legend(title="Window length")
    axes[1].grid(True)

    plt.tight_layout()

    # Save figure
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        OUTPUT_DIR
        / f"curvature_windows_segment_{SEGMENT_ID}.png"
    )

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    print()
    print(f"Figure saved to: {output_file}")

    plt.show()


if __name__ == "__main__":
    main()