import time

import numpy as np

from src.models.alignment import (
    AlignmentElement,
    TrackAlignment,
)

from src.geometry.clothoid import Clothoid

from src.io.dxf_writer import write_alignment_dxf

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def test_clothoid_projection_accuracy(
    alignment: TrackAlignment,
    n_points: int = 1000,
):
    """
    Test clothoid projection accuracy using synthetic points.

    Points are generated at known chainages and lateral offsets.
    """

    rng = np.random.default_rng(42)

    # Clothoid intervals
    intervals = [
        (100.0, 160.0),
        (310.0, 370.0),
    ]

    # Generate random chainages on both clothoids
    interval_indices = rng.integers(
        0,
        len(intervals),
        size=n_points,
    )

    true_chainages = np.zeros(n_points)

    for i, interval_index in enumerate(interval_indices):

        start, end = intervals[interval_index]

        true_chainages[i] = rng.uniform(
            start + 1.0,
            end - 1.0,
        )

    # Random signed lateral offsets
    true_offsets = rng.uniform(
        -2.0,
        2.0,
        size=n_points,
    )

    # Generate synthetic measured points
    points = np.zeros((n_points, 2))

    for i, (s, offset) in enumerate(
        zip(true_chainages, true_offsets)
    ):

        position = alignment.position(s)
        heading = alignment.heading(s)

        normal = np.array([
            -np.sin(heading),
            np.cos(heading),
        ])

        points[i] = position + offset * normal

    # Run projection
    start_time = time.perf_counter()

    projection = alignment.project_points(points)

    elapsed = time.perf_counter() - start_time

    # Calculate errors
    chainage_errors = (
        projection.chainages - true_chainages
    )

    offset_errors = (
        projection.residuals - true_offsets
    )

    # Statistics
    chainage_rms = np.sqrt(
        np.mean(chainage_errors**2)
    )

    offset_rms = np.sqrt(
        np.mean(offset_errors**2)
    )

    print("\nClothoid projection accuracy test")
    print("---------------------------------")

    print(f"Points: {n_points}")

    print(
        f"Chainage RMS error: "
        f"{chainage_rms:.9f} m"
    )

    print(
        f"Chainage max error: "
        f"{np.max(np.abs(chainage_errors)):.9f} m"
    )

    print(
        f"Offset RMS error: "
        f"{offset_rms:.9f} m"
    )

    print(
        f"Offset max error: "
        f"{np.max(np.abs(offset_errors)):.9f} m"
    )

    print(
        f"Projection time: "
        f"{elapsed:.3f} s"
    )

def main():

    radius = 300.0
    kappa = 1.0 / radius

    elements = [
        AlignmentElement(
            length=100.0,
            curvature=0.0,
        ),
        AlignmentElement(
            length=60.0,
            curvature=0.0,
            end_curvature=kappa,
        ),
        AlignmentElement(
            length=150.0,
            curvature=kappa,
        ),
        AlignmentElement(
            length=60.0,
            curvature=kappa,
            end_curvature=0.0,
        ),
        AlignmentElement(
            length=100.0,
            curvature=0.0,
        ),
    ]

    alignment = TrackAlignment(
        start_e=650000.0,
        start_n=240000.0,
        start_heading=0.0,
        elements=elements,
    )

    print("Alignment length:", alignment.length)
    print("Element count:", alignment.element_count)

    print("\nElement boundaries:")

    for i, state in enumerate(alignment.states):

        print(
            f"{i:2d} "
            f"E={state[0]:.4f} "
            f"N={state[1]:.4f} "
            f"heading={np.degrees(state[2]):.6f} deg"
        )

    print("\nGeometry along alignment:")
    print(
        "Chainage       Easting       Northing"
        "     Heading       Curvature"
    )

    for s in [
        0.0,
        100.0,
        115.0,
        130.0,
        145.0,
        160.0,
        235.0,
        310.0,
        325.0,
        340.0,
        355.0,
        370.0,
        470.0,
    ]:

        position = alignment.position(s)
        heading = alignment.heading(s)
        curvature = alignment.curvature(s)

        print(
            f"{s:8.1f} "
            f"{position[0]:13.4f} "
            f"{position[1]:13.4f} "
            f"{np.degrees(heading):12.6f} "
            f"{curvature:+12.8f}"
        )

    print("\nClothoid projection test:")

    test_chainages = np.array([
        110.0,
        125.0,
        140.0,
        155.0,
        320.0,
        340.0,
        360.0,
    ])

    test_points = []

    for s in test_chainages:

        p = alignment.position(s)
        h = alignment.heading(s)

        normal = np.array([
            -np.sin(h),
            np.cos(h),
        ])

        test_points.append(
            p + 0.5 * normal
        )

    test_points = np.array(test_points)

    projection = alignment.project_points(test_points)

    for s_true, s_proj, residual in zip(
        test_chainages,
        projection.chainages,
        projection.residuals,
    ):

        print(
            f"true={s_true:8.3f} "
            f"projected={s_proj:8.3f} "
            f"residual={residual:+.4f}"
        )

    print("\nGeometry conversion test:")

    geometries = alignment.to_geometry()

    for i, geometry in enumerate(geometries):

        print(
            f"{i}: {type(geometry).__name__}"
        )

        if isinstance(geometry, Clothoid):

            start = geometry.position(0.0)
            end = geometry.position(geometry.length)

            expected_start = alignment.states[i, :2]
            expected_end = alignment.states[i + 1, :2]

            start_error = np.linalg.norm(
                start - expected_start
            )

            end_error = np.linalg.norm(
                end - expected_end
            )

            print(
                f"   start error: {start_error:.9f} m"
            )

            print(
                f"   end error:   {end_error:.9f} m"
            )

    test_clothoid_projection_accuracy(
        alignment,
        n_points=1000,
    )

    write_alignment_dxf(
        file_path=PROJECT_ROOT / "data" / "results" / "test_clothoid.dxf",
        points=np.empty((0, 2)),
        alignment=alignment,
        sampling_step=0.5,
    )

    print("\nDXF exported: test_clothoid.dxf")

if __name__ == "__main__":
    main()