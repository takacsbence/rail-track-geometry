from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.io.gnss_logger_reader import (
    GnssLoggerReader,
)

from src.processing.trajectory_builder import (
    TrajectoryBuilder,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "gnss_log_2026_05_29_16_00_11.txt"
)


def main():

    # Load GNSS Logger observations
    reader = GnssLoggerReader(DATA_FILE)

    data = reader.read()

    # Build trajectory
    builder = TrajectoryBuilder(
        max_accuracy=0.20,
        max_time_gap=5.0,
        max_distance_gap=30.0,
        stationary_speed_threshold=0.2,
        stationary_radius=0.10,
        remove_stationary_points=True,
    )

    trajectory = builder.build(data["Fix"])

    print()
    print("Trajectory statistics")
    print("---------------------")

    print(f"Observations: {trajectory.size}")
    print(f"Segments: {trajectory.segment_count}")
    print(f"Observed length: {trajectory.length:.2f} m")

    print()
    print("Segment statistics")
    print("------------------")

    for segment_id in np.unique(trajectory.segment_id):

        segment = trajectory.get_segment(segment_id)

        print(
            f"Segment {segment_id:3d}: "
            f"{segment.size:5d} points, "
            f"{segment.length:8.2f} m"
        )

    # Plot trajectory segments
    fig, ax = plt.subplots(figsize=(10, 10))

    for segment_id in np.unique(trajectory.segment_id):

        segment = trajectory.get_segment(segment_id)

        ax.plot(
            segment.e,
            segment.n,
            ".-",
            markersize=2,
            linewidth=0.7,
        )

    ax.set_aspect("equal")

    ax.set_xlabel("EOV Easting [m]")
    ax.set_ylabel("EOV Northing [m]")

    ax.set_title("GNSS trajectory segments")

    ax.grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()