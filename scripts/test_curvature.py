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
    estimate_curvature,
    estimate_curvature_polynomial,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "gnss_log_2026_05_29_16_00_11.txt"
)


def main():

    # Load GNSS Logger data
    reader = GnssLoggerReader(DATA_FILE)
    data = reader.read()

    # Build trajectory
    builder = TrajectoryBuilder(
        max_accuracy=0.20,
        max_time_gap=5.0,
        max_distance_gap=30.0,
    )

    trajectory = builder.build(data["Fix"])

    segment_id = 0

    segment = trajectory.get_segment(segment_id)

    print()
    print("Trajectory segment")
    print("------------------")
    print(f"Segment: {segment_id}")
    print(f"Points: {segment.size}")
    print(f"Length: {segment.length:.2f} m")

    # Estimate curvature
    profile = estimate_curvature(
        trajectory=trajectory,
        segment_id=segment_id,
        window_length=50.0,
        step=5.0,
        min_points=5,
    )

    polynomial_profile = estimate_curvature_polynomial(
        trajectory=trajectory,
        segment_id=segment_id,
        window_length=50.0,
        step=5.0,
        min_points=5,
    )

    valid = np.isfinite(profile.curvature)

    print()
    print("Curvature statistics")
    print("--------------------")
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
            f"{np.nanmedian(profile.rms):.3f} m"
        )

    # Plot curvature profile
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(14, 8),
        sharex=True,
    )

    # Curvature comparison
    axes[0].plot(
        profile.distance,
        profile.curvature,
        label="Circle fitting",
        linewidth=0.8,
        alpha=0.7,
    )

    axes[0].plot(
        polynomial_profile.distance,
        polynomial_profile.curvature,
        label="Polynomial fitting",
        linewidth=1.0,
        alpha=0.8,
    )

    axes[0].axhline(
        0.0,
        color="black",
        linewidth=0.5,
    )

    axes[0].set_ylabel("Curvature [1/m]")
    axes[0].set_title("Curvature estimation comparison")
    axes[0].legend()
    axes[0].grid(True)

    # RMS comparison
    axes[1].plot(
        profile.distance,
        profile.rms * 100.0,
        label="Circle fitting",
        linewidth=0.8,
        alpha=0.7,
    )

    axes[1].plot(
        polynomial_profile.distance,
        polynomial_profile.rms * 100.0,
        label="Polynomial fitting",
        linewidth=1.0,
        alpha=0.8,
    )

    axes[1].set_ylabel("Fitting RMS [cm]")
    axes[1].set_xlabel("Distance along trajectory [m]")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()

    output_dir = PROJECT_ROOT / "data" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = (
            output_dir
            / f"curvature_comparison_segment_{segment_id}.png"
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