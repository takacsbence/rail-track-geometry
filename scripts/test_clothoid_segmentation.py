import numpy as np
import matplotlib.pyplot as plt

from src.models.alignment import (
    AlignmentElement,
    TrackAlignment,
)

from src.geometry.curvature import CurvatureProfile
from src.processing.curvature_segmentation import segment_curvature


def create_test_alignment() -> TrackAlignment:
    """
    Create a synthetic alignment:

    line -> clothoid -> arc -> clothoid -> line
    """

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

    return TrackAlignment(
        start_e=650000.0,
        start_n=240000.0,
        start_heading=0.0,
        elements=elements,
    )


def create_curvature_profile(
    alignment: TrackAlignment,
    step: float = 1.0,
    noise_std: float = 0.0,
    seed: int = 42,
) -> CurvatureProfile:
    """
    Generate a synthetic curvature profile.

    Samples are located at the centers of 1 m intervals.
    """

    rng = np.random.default_rng(seed)

    n = int(np.ceil(alignment.length / step))

    distances = (
        np.arange(n, dtype=np.float64) + 0.5
    ) * step

    distances = distances[
        distances < alignment.length
    ]

    true_curvature = np.array([
        alignment.curvature(float(s))
        for s in distances
    ])

    curvature = true_curvature.copy()

    if noise_std > 0.0:
        curvature += rng.normal(
            loc=0.0,
            scale=noise_std,
            size=len(curvature),
        )

    return CurvatureProfile(
        distance=distances,
        curvature=curvature,
        radius=np.where(
            np.abs(curvature) > 1e-12,
            1.0 / np.maximum(np.abs(curvature), 1e-12),
            np.inf,
        ),
        rms=np.full_like(curvature, noise_std),
        point_count=np.ones(
            len(curvature),
            dtype=np.int32,
        ),
    )


def print_segments(segments):

    print("\nDetected segments")
    print("-----------------")

    for segment in segments:

        if segment.segment_type == "clothoid":

            print(
                f"{segment.start_distance:7.1f} - "
                f"{segment.end_distance:7.1f} m "
                f"clothoid "
                f"k0={segment.start_curvature:+.7f} "
                f"k1={segment.end_curvature:+.7f}"
            )

        else:

            print(
                f"{segment.start_distance:7.1f} - "
                f"{segment.end_distance:7.1f} m "
                f"{segment.segment_type:10s} "
                f"k={segment.mean_curvature:+.7f}"
            )


def plot_segments(
    profile: CurvatureProfile,
    segments,
    title: str,
):

    plt.figure(figsize=(12, 5))

    plt.plot(
        profile.distance,
        profile.curvature,
        ".",
        markersize=2,
        color="gray",
        label="Synthetic curvature",
    )

    for segment in segments:

        x = np.linspace(
            segment.start_distance,
            segment.end_distance,
            100,
        )

        if segment.segment_type == "clothoid":

            k = np.linspace(
                segment.start_curvature,
                segment.end_curvature,
                100,
            )

            color = "red"

        else:

            k = np.full_like(
                x,
                segment.mean_curvature,
            )

            color = (
                "green"
                if segment.segment_type == "line"
                else "blue"
            )

        plt.plot(
            x,
            k,
            color=color,
            linewidth=2,
        )

        plt.axvline(
            segment.start_distance,
            color="black",
            alpha=0.15,
        )

    plt.xlabel("Chainage [m]")
    plt.ylabel("Curvature [1/m]")
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def run_test(noise_std: float):

    alignment = create_test_alignment()

    profile = create_curvature_profile(
        alignment=alignment,
        step=1.0,
        noise_std=noise_std,
    )

    segments = segment_curvature(
        profile=profile,
        straight_threshold=0.0005,
        min_segment_length=40.0,
        penalty=0.00001,
        clothoid_penalty=0.000001,
    )

    print(
        f"\nNoise standard deviation: {noise_std}"
    )

    print_segments(segments)

    plot_segments(
        profile,
        segments,
        title=f"Clothoid segmentation, noise={noise_std}",
    )


def main():

    # Noise-free test
    run_test(noise_std=0.0)

    # Noisy test
    run_test(noise_std=0.0001)


if __name__ == "__main__":
    main()