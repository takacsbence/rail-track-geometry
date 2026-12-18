from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.io.gnss_logger_reader import GnssLoggerReader
from src.processing.trajectory_builder import TrajectoryBuilder

from src.geometry.curvature import (
    estimate_curvature_polynomial,
)

from src.processing.curvature_segmentation import (
    segment_curvature,
)

from src.fitting.adaptive_fit import (
    adaptive_fit,
)

from src.fitting.initial_alignment import (
    build_initial_alignment,
)
from src.fitting.alignment_fit import (
    fit_alignment,
)

from src.io.dxf_writer import write_alignment_dxf

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "gnss_log_2026_05_29_16_00_11.txt"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "results"

SEGMENT_ID = 0

START_S = 6697.5
END_S = 7212.5


def main():

    # Load GNSS Logger observations
    reader = GnssLoggerReader(DATA_FILE)
    data = reader.read()

    # Build GNSS trajectory
    builder = TrajectoryBuilder(
        max_accuracy=0.20,
        max_time_gap=5.0,
        max_distance_gap=30.0,
    )

    trajectory = builder.build(data["Fix"])

    # Estimate local curvature
    profile = estimate_curvature_polynomial(
        trajectory=trajectory,
        segment_id=SEGMENT_ID,
        window_length=50.0,
        step=5.0,
        min_points=5,
    )

    # Initial curvature segmentation
    segments = segment_curvature(
        profile,
        straight_threshold=0.0005,
        min_segment_length=40.0,
        penalty=0.00005,
        max_gap_length=30.0,
    )

    # Independent adaptive geometric fitting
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
    print("Adaptive fitting")
    print("----------------")
    print(f"Initial segments: {len(segments)}")
    print(f"Fitted elements: {len(fitted_elements)}")

    section_elements = [
        element
        for element in fitted_elements
        if (
                element.end_distance > START_S
                and element.start_distance < END_S
        )
    ]

    print()
    print("Selected geometric elements")
    print("---------------------------")

    for element in section_elements:
        print(
            f"{element.start_distance:.1f} - "
            f"{element.end_distance:.1f} m "
            f"{element.element_type}"
        )

    segment = trajectory.get_segment(SEGMENT_ID)

    # Select the section to fit
    mask = (
        (segment.distance >= START_S)
        & (segment.distance <= END_S)
    )

    points = segment.coordinates[mask]

    print()
    print("GNSS section")
    print("------------")
    print(f"Segment: {SEGMENT_ID}")
    print(f"Chainage: {START_S:.1f} - {END_S:.1f} m")
    print(f"GNSS points: {len(points)}")

    if len(points) < 10:
        raise ValueError(
            "Insufficient GNSS points for alignment fitting."
        )

    # Initial G1-continuous alignment
    initial_alignment = build_initial_alignment(
        trajectory=trajectory,
        fitted_elements=fitted_elements,
        segment_id=SEGMENT_ID,
        start_distance=START_S,
        end_distance=END_S,
    )
    print()
    print("Initial alignment")
    print("-----------------")

    print(f"Start chainage: {START_S:.2f} m")
    print(f"End chainage: {END_S:.2f} m")
    print(f"Alignment length: {initial_alignment.length:.2f} m")
    print(f"Element count: {initial_alignment.element_count}")

    print()
    print("Initial elements")
    print("----------------")

    for i, element in enumerate(initial_alignment.elements):
        print(
            f"{i:3d} "
            f"{element.element_type:5s} "
            f"L={element.length:9.3f} m "
            f"k={element.curvature:+.7f} 1/m "
            f"R={element.radius:9.2f} m"
        )

    initial_projection = initial_alignment.project_points(
        points
    )

    initial_rms = np.sqrt(
        np.mean(initial_projection.distances ** 2)
    )

    print()
    print("Initial continuous alignment")
    print("----------------------------")

    print(f"Elements: {initial_alignment.element_count}")
    print(f"Length: {initial_alignment.length:.2f} m")
    print(f"Initial RMS: {initial_rms * 100:.2f} cm")

    # Fit alignment to GNSS observations
    result = fit_alignment(
        points=points,
        initial_alignment=initial_alignment,
        min_element_length=10.0,
        max_curvature=0.05,
        f_scale=0.05,
        max_nfev=2000,
    )

    print()
    print("Alignment fitting")
    print("-----------------")

    print(f"Success: {result.success}")
    print(f"Message: {result.message}")
    print(f"Function evaluations: {result.iterations}")

    print(
        f"Initial RMS: "
        f"{result.initial_rms * 100:.2f} cm"
    )

    print(
        f"Final RMS: "
        f"{result.final_rms * 100:.2f} cm"
    )

    print()
    print("Fitted elements")
    print("---------------")

    for i, element in enumerate(result.alignment.elements):

        print(
            f"{i:3d} "
            f"{element.element_type:5s} "
            f"L={element.length:9.3f} m "
            f"k={element.curvature:+.7f} 1/m "
            f"R={element.radius:9.2f} m"
        )

    # Check geometric continuity
    print()
    print("Alignment continuity")
    print("--------------------")

    for i in range(1, result.alignment.element_count):
        s = result.alignment.chainages[i]

        p = result.alignment.position(s)
        state = result.alignment.states[i]

        position_error = np.linalg.norm(p - state[:2])

        heading_error = abs(
            result.alignment.heading(s) - state[2]
        )

        print(
            f"Junction {i}: "
            f"position={position_error:.3e} m, "
            f"heading={heading_error:.3e} rad"
        )

    # Project GNSS points onto fitted alignment
    projection = result.alignment.project_points(points)

    # Check projection chainage monotonicity
    chainage_differences = np.diff(projection.chainages)

    print()
    print("Projection chainage diagnostics")
    print("------------------------------")

    print(
        f"Non-monotonic projections: "
        f"{np.sum(chainage_differences < -0.01)}"
    )

    print(
        f"Minimum chainage difference: "
        f"{np.min(chainage_differences):.3f} m"
    )

    print()
    print("Residual statistics")
    print("-------------------")

    print(
        f"Median distance: "
        f"{np.median(projection.distances) * 100:.2f} cm"
    )

    print(
        f"95th percentile: "
        f"{np.percentile(projection.distances, 95) * 100:.2f} cm"
    )

    print(
        f"Maximum distance: "
        f"{np.max(projection.distances) * 100:.2f} cm"
    )
    print(
        f"Signed residual RMS: "
        f"{np.sqrt(np.mean(projection.residuals ** 2)) * 100:.2f} cm"
    )

    print(
        f"Orthogonal distance RMS: "
        f"{np.sqrt(np.mean(projection.distances ** 2)) * 100:.2f} cm"
    )
    print()
    print("Endpoint projection diagnostics")
    print("-------------------------------")

    endpoint_tolerance = 1e-6

    at_start = (
            projection.chainages <= endpoint_tolerance
    )

    at_end = (
            projection.chainages
            >= result.alignment.length - endpoint_tolerance
    )

    endpoint_mask = at_start | at_end

    print(
        f"Points projected to alignment endpoints: "
        f"{np.sum(endpoint_mask)}"
    )

    if np.any(endpoint_mask):
        print(
            f"Maximum endpoint distance: "
            f"{np.max(projection.distances[endpoint_mask]) * 100:.2f} cm"
        )

        print(
            f"Endpoint RMS: "
            f"{np.sqrt(np.mean(projection.distances[endpoint_mask] ** 2)) * 100:.2f} cm"
        )

    interior_mask = ~endpoint_mask

    if np.any(interior_mask):
        print(
            f"Interior RMS: "
            f"{np.sqrt(np.mean(projection.distances[interior_mask] ** 2)) * 100:.2f} cm"
        )

    # Generate alignment coordinates
    chainages = np.linspace(
        0.0,
        result.alignment.length,
        1000,
    )

    fitted_points = np.array([
        result.alignment.position(s)
        for s in chainages
    ])

    # Create plots
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 10),
    )

    # Horizontal geometry
    axes[0].plot(
        points[:, 0],
        points[:, 1],
        ".",
        label="GNSS observations",
        markersize=4,
    )

    axes[0].plot(
        fitted_points[:, 0],
        fitted_points[:, 1],
        "-",
        label="Fitted alignment",
        linewidth=1.5,
    )

    axes[0].set_aspect("equal")
    axes[0].set_xlabel("EOV Easting [m]")
    axes[0].set_ylabel("EOV Northing [m]")
    axes[0].set_title("GNSS track alignment fitting")
    axes[0].legend()
    axes[0].grid(True)

    # Orthogonal residuals
    axes[1].plot(
        projection.chainages,
        projection.residuals * 100.0,
        ".",
        markersize=4,
    )

    axes[1].axhline(
        0.0,
        color="black",
        linewidth=0.5,
    )

    axes[1].set_xlabel("Alignment chainage [m]")
    axes[1].set_ylabel("Signed residual [cm]")
    axes[1].set_title("GNSS alignment residuals")
    axes[1].grid(True)

    plt.tight_layout()

    # Save figure
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        OUTPUT_DIR
        / f"alignment_fit_segment_{SEGMENT_ID}.png"
    )

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    print()
    print(f"Figure saved to: {output_file}")

    # Export GNSS observations and fitted alignment to DXF
    dxf_file = (
            OUTPUT_DIR
            / f"alignment_fit_segment_{SEGMENT_ID}.dxf"
    )

    write_alignment_dxf(
        file_path=dxf_file,
        points=points,
        alignment=result.alignment,
        sampling_step=0.5,
    )

    print()
    print(f"DXF saved to: {dxf_file}")

    plt.show()


if __name__ == "__main__":
    main()