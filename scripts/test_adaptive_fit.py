from pathlib import Path

import numpy as np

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
from src.fitting.adaptive_fit import (
    adaptive_fit,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "data" / "raw" / "gnss_log_2026_05_29_16_00_11.txt"

SEGMENT_ID = 0


def main():

    reader = GnssLoggerReader(DATA_FILE)
    data = reader.read()

    builder = TrajectoryBuilder(
        max_accuracy=0.20,
        max_time_gap=5.0,
        max_distance_gap=30.0,
    )

    trajectory = builder.build(data["Fix"])

    profile = estimate_curvature_polynomial(
        trajectory=trajectory,
        segment_id=SEGMENT_ID,
        window_length=50.0,
        step=5.0,
        min_points=5,
    )

    segments = segment_curvature(
        profile,
        straight_threshold=0.0005,
        min_segment_length=40.0,
        penalty=0.00005,
        max_gap_length=30.0,
    )

    fitted_elements = adaptive_fit(
        trajectory=trajectory,
        segments=segments,
        segment_id=SEGMENT_ID,
        max_rms=0.10,
        min_length=30.0,
        min_points=6,
        max_depth=5,
    )

    print()
    print("Adaptive geometric fitting")
    print("--------------------------")

    for i, element in enumerate(fitted_elements):

        print(
            f"{i:3d} "
            f"{element.start_distance:8.1f} - "
            f"{element.end_distance:8.1f} m "
            f"{element.element_type:5s} "
            f"R={element.radius:9.1f} m "
            f"RMS={element.rms * 100:7.2f} cm "
            f"MAX={element.max_residual * 100:7.2f} cm "
            f"N={element.point_count:3d}"
        )

    print()
    print("Summary")
    print("-------")

    print(f"Initial segments: {len(segments)}")
    print(f"Fitted elements: {len(fitted_elements)}")

    if fitted_elements:

        rms = np.array([
            element.rms
            for element in fitted_elements
        ])

        print(
            f"Median RMS: "
            f"{np.median(rms) * 100:.2f} cm"
        )

        print(
            f"Maximum RMS: "
            f"{np.max(rms) * 100:.2f} cm"
        )


if __name__ == "__main__":
    main()