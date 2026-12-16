import numpy as np

from src.models.alignment import (
    AlignmentElement,
    TrackAlignment,
)


def main():

    alignment = TrackAlignment(
        start_e=650000.0,
        start_n=240000.0,
        start_heading=0.0,
        elements=[
            AlignmentElement(
                length=100.0,
                curvature=0.0,
            ),
            AlignmentElement(
                length=100.0,
                curvature=0.01,
            ),
            AlignmentElement(
                length=100.0,
                curvature=0.0,
            ),
        ],
    )

    # Generate exact alignment points
    chainages = np.arange(
        0.0,
        alignment.length + 1.0,
        10.0,
    )

    exact_points = np.array([
        alignment.position(s)
        for s in chainages
    ])

    # Add deterministic lateral offsets
    offsets = np.full(len(chainages), 0.05)

    noisy_points = []

    for s, point, offset in zip(
        chainages,
        exact_points,
        offsets,
    ):

        heading = alignment.heading(s)

        normal = np.array([
            -np.sin(heading),
            np.cos(heading),
        ])

        noisy_points.append(
            point + offset * normal
        )

    noisy_points = np.asarray(noisy_points)

    # Project points onto alignment
    projection = alignment.project_points(
        noisy_points
    )

    print()
    print("Projection statistics")
    print("---------------------")

    print(
        f"Maximum chainage error: "
        f"{np.max(np.abs(projection.chainages - chainages)):.6f} m"
    )

    print(
        f"Mean signed residual: "
        f"{np.mean(projection.residuals):.6f} m"
    )

    print(
        f"RMS distance: "
        f"{np.sqrt(np.mean(projection.distances**2)):.6f} m"
    )

    print()
    print("First projections")
    print("-----------------")

    for i in range(min(10, len(chainages))):

        print(
            f"s={chainages[i]:7.2f} "
            f"projected={projection.chainages[i]:7.2f} "
            f"residual={projection.residuals[i]:+.4f} m "
            f"element={projection.element_indices[i]}"
        )


if __name__ == "__main__":
    main()