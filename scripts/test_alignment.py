import numpy as np
import matplotlib.pyplot as plt

from src.models.alignment import (
    AlignmentElement,
    TrackAlignment,
)


def main():

    alignment = TrackAlignment(
        start_e=650000.0,
        start_n=240000.0,
        start_heading=np.deg2rad(30.0),
        elements=[
            AlignmentElement(
                length=100.0,
                curvature=0.0,
            ),
            AlignmentElement(
                length=80.0,
                curvature=0.01,
            ),
            AlignmentElement(
                length=120.0,
                curvature=0.0,
            ),
            AlignmentElement(
                length=100.0,
                curvature=-0.005,
            ),
        ],
    )

    print()
    print("Track alignment")
    print("---------------")

    print(f"Elements: {alignment.element_count}")
    print(f"Length: {alignment.length:.2f} m")

    print()
    print("Element boundaries")
    print("------------------")

    for i, (s, state) in enumerate(
        zip(
            alignment.chainages,
            alignment.states,
        )
    ):

        print(
            f"{i:2d} "
            f"s={s:8.2f} m "
            f"E={state[0]:12.3f} "
            f"N={state[1]:12.3f} "
            f"heading={np.rad2deg(state[2]):8.3f} deg"
        )

    # Check geometry conversion
    geometries = alignment.to_geometry()

    print()
    print("Geometric elements")
    print("------------------")

    for i, geometry in enumerate(geometries):

        print(
            f"{i:2d}: {type(geometry).__name__}"
        )

    # Sample alignment
    s_values = np.linspace(
        0.0,
        alignment.length,
        1000,
    )

    coordinates = np.array([
        alignment.position(s)
        for s in s_values
    ])

    curvature = np.array([
        alignment.curvature(s)
        for s in s_values
    ])

    # Plot alignment
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 9),
    )

    axes[0].plot(
        coordinates[:, 0],
        coordinates[:, 1],
        linewidth=1.5,
    )

    axes[0].set_aspect("equal")

    axes[0].set_xlabel("EOV Easting [m]")
    axes[0].set_ylabel("EOV Northing [m]")

    axes[0].set_title("Continuous railway alignment")

    axes[0].grid(True)

    axes[1].plot(
        s_values,
        curvature,
        linewidth=1.5,
    )

    axes[1].set_xlabel("Chainage [m]")
    axes[1].set_ylabel("Curvature [1/m]")

    axes[1].set_title("Alignment curvature")

    axes[1].grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()