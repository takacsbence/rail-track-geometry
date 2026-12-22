from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.io.gnss_logger_reader import GnssLoggerReader

from src.processing.imu_synchronization import (
    synchronize_gyro_gnss,
)

from src.processing.trajectory_builder import TrajectoryBuilder

from src.geometry.curvature import (
    estimate_curvature_polynomial,
)

from src.geometry.imu_curvature import (
    estimate_curvature_imu,
    resample_imu_curvature,
    imu_to_curvature_profile,
)

from src.processing.imu_chainage import (
    assign_imu_chainage,
)

from src.processing.curvature_segmentation import (
    segment_curvature
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "gnss_log_2026_05_29_16_00_11.txt"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "results"

def plot_segmentation_comparison(
    gnss_profile,
    imu_profile,
    gnss_segments,
    imu_segments,
    start_s=0.0,
    end_s=1000.0,
    output_file=None,
):
    """
    Compare GNSS and IMU curvature segmentation.
    """

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(15, 8),
        sharex=True,
    )

    datasets = [
        (
            axes[0],
            gnss_profile.distance,
            gnss_profile.curvature,
            gnss_segments,
            "GNSS curvature segmentation",
        ),
        (
            axes[1],
            imu_profile.distance,
            imu_profile.curvature,
            imu_segments,
            "IMU curvature segmentation",
        ),
    ]

    colors = {
        "line": "lightgray",
        "left_arc": "lightgreen",
        "right_arc": "lightcoral",
    }

    for ax, distance, curvature, segments, title in datasets:

        ax.plot(
            distance,
            curvature,
            color="black",
            linewidth=1.2,
        )

        for segment in segments:

            if (
                segment.end_distance <= start_s
                or segment.start_distance >= end_s
            ):
                continue

            ax.axvspan(
                max(segment.start_distance, start_s),
                min(segment.end_distance, end_s),
                color=colors.get(
                    segment.segment_type,
                    "lightgray",
                ),
                alpha=0.4,
            )

        ax.axhline(
            0.0,
            color="black",
            linewidth=0.6,
        )

        ax.set_ylabel("Curvature [1/m]")
        ax.set_title(title)
        ax.grid(True)

    axes[-1].set_xlim(start_s, end_s)
    axes[-1].set_xlabel("Chainage [m]")

    fig.tight_layout()

    if output_file is not None:
        fig.savefig(
            output_file,
            dpi=300,
            bbox_inches="tight",
        )

    plt.show()

def plot_curvature_comparison(
    profile,
    imu_result,
    start_s=0.0,
    end_s=1000.0,
    output_file=None,
):
    """
    Compare GNSS-derived and IMU-derived curvature
    on a common trajectory chainage axis.
    """

    # GNSS curvature
    gnss_s = np.asarray(
        profile.distance,
        dtype=np.float64,
    )

    gnss_k = np.asarray(
        profile.curvature,
        dtype=np.float64,
    )

    gnss_mask = (
        np.isfinite(gnss_s)
        & np.isfinite(gnss_k)
        & (gnss_s >= start_s)
        & (gnss_s <= end_s)
    )

    # IMU curvature
    imu_s = imu_result[
        "ChainageMeters"
    ].to_numpy(dtype=np.float64)

    imu_k = imu_result[
        "CurvaturePerMeter"
    ].to_numpy(dtype=np.float64)

    imu_mask = (
        np.isfinite(imu_s)
        & np.isfinite(imu_k)
        & (imu_s >= start_s)
        & (imu_s <= end_s)
    )

    # Sort by chainage
    gnss_order = np.argsort(
        gnss_s[gnss_mask]
    )

    imu_order = np.argsort(
        imu_s[imu_mask]
    )

    gnss_s = gnss_s[gnss_mask][gnss_order]
    gnss_k = gnss_k[gnss_mask][gnss_order]

    imu_s = imu_s[imu_mask][imu_order]
    imu_k = imu_k[imu_mask][imu_order]

    # Create figure
    fig, ax = plt.subplots(
        figsize=(15, 6)
    )

    ax.plot(
        gnss_s,
        gnss_k,
        color="tab:blue",
        linewidth=2.0,
        label="GNSS curvature",
    )

    ax.plot(
        imu_s,
        imu_k,
        color="tab:orange",
        linewidth=1.0,
        alpha=0.8,
        label="IMU curvature",
    )

    ax.axhline(
        0.0,
        color="black",
        linewidth=0.8,
    )

    ax.set_xlim(start_s, end_s)

    ax.set_xlabel(
        "GNSS trajectory chainage [m]"
    )

    ax.set_ylabel(
        "Curvature [1/m]"
    )

    ax.set_title(
        "GNSS and IMU curvature comparison"
    )

    ax.grid(True)
    ax.legend()

    fig.tight_layout()

    if output_file is not None:
        fig.savefig(
            output_file,
            dpi=300,
            bbox_inches="tight",
        )

    plt.show()

def main():

    reader = GnssLoggerReader(DATA_FILE)
    data = reader.read()

    synchronized = synchronize_gyro_gnss(
        gyro=data["UncalGyro"],
        fixes=data["Fix"],
    )

    result = estimate_curvature_imu(
        synchronized=synchronized,
        min_speed=1.0,
        smoothing_seconds=0.5,
        gyro_axis="Z",
        gyro_sign=1.0,
    )

    curvature = result[
        "CurvaturePerMeter"
    ].to_numpy()

    valid = np.isfinite(curvature)

    print()
    print("IMU curvature statistics")
    print("------------------------")

    print(f"Observations: {len(result)}")
    print(f"Valid curvature values: {np.sum(valid)}")

    if np.any(valid):

        print(
            f"Median curvature: "
            f"{np.median(curvature[valid]):+.7f} 1/m"
        )

        print(
            f"Minimum curvature: "
            f"{np.min(curvature[valid]):+.7f} 1/m"
        )

        print(
            f"Maximum curvature: "
            f"{np.max(curvature[valid]):+.7f} 1/m"
        )

    builder = TrajectoryBuilder(
        max_accuracy=0.20,
        max_time_gap=5.0,
        max_distance_gap=30.0,
    )

    trajectory = builder.build(data["Fix"])

    gnss_profile = estimate_curvature_polynomial(
        trajectory=trajectory,
        segment_id=0,
        window_length=80.0,
        step=5.0,
        min_points=5,
    )

    gnss_segments = segment_curvature(
        gnss_profile,
        straight_threshold=0.0005,
        min_segment_length=40.0,
        penalty=0.00005,
        max_gap_length=30.0,
    )

    result = assign_imu_chainage(
        imu=result,
        fixes=data["Fix"],
        trajectory=trajectory,
        segment_id=0,
        max_accuracy=0.20,
        max_time_gap=5.0,
    )

    valid = result["ChainageMeters"].notna()

    print()
    print("IMU chainage assignment")
    print("-----------------------")

    print(f"Total IMU observations: {len(result)}")
    print(f"Assigned observations: {valid.sum()}")

    print(
        f"Assignment ratio: "
        f"{100.0 * valid.mean():.2f}%"
    )

    if valid.any():
        print(
            f"Chainage range: "
            f"{result.loc[valid, 'ChainageMeters'].min():.2f} - "
            f"{result.loc[valid, 'ChainageMeters'].max():.2f} m"
        )

    profile = estimate_curvature_polynomial(
        trajectory=trajectory,
        segment_id=0,
        window_length=80.0,
        step=5.0,
        min_points=5,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison_file = (
            OUTPUT_DIR / "gnss_imu_curvature_comparison.png"
    )

    plot_curvature_comparison(
        profile=profile,
        imu_result=result,
        start_s=0.0,
        end_s=1000.0,
        output_file=comparison_file,
    )

    print()
    print(f"Comparison figure saved to: {comparison_file}")

    imu_profile = resample_imu_curvature(
        imu=result,
        start_s=0.0,
        end_s=1000.0,
        step=1.0,
        smoothing_length=5.0,
        min_samples=3,
        max_gap=10.0,
    )

    valid = imu_profile["CurvaturePerMeter"].notna()

    print()
    print("Resampled IMU curvature")
    print("-----------------------")

    print(f"Grid points: {len(imu_profile)}")
    print(f"Valid curvature values: {valid.sum()}")
    print(f"Missing curvature values: {(~valid).sum()}")

    if valid.any():
        k = imu_profile.loc[
            valid,
            "CurvaturePerMeter",
        ]

        print(f"Minimum curvature: {k.min():+.7f} 1/m")
        print(f"Maximum curvature: {k.max():+.7f} 1/m")

    # Convert IMU curvature to CurvatureProfile
    imu_curvature_profile = imu_to_curvature_profile(
        imu_profile
    )

    # Segment GNSS curvature
    gnss_segments = segment_curvature(
        gnss_profile,
        straight_threshold=0.0005,
        min_segment_length=40.0,
        penalty=0.00005,
        max_gap_length=30.0,
    )

    # Segment IMU curvature
    imu_segments = segment_curvature(
        imu_curvature_profile,
        straight_threshold=0.0005,
        min_segment_length=40.0,
        penalty=0.00005,
        max_gap_length=30.0,
    )

    print()
    print("Segmentation comparison")
    print("-----------------------")

    print(f"GNSS segments: {len(gnss_segments)}")
    print(f"IMU segments: {len(imu_segments)}")

    # Save comparison figure
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison_file = (
            OUTPUT_DIR / "gnss_imu_segmentation_comparison.png"
    )

    plot_segmentation_comparison(
        gnss_profile=gnss_profile,
        imu_profile=imu_curvature_profile,
        gnss_segments=gnss_segments,
        imu_segments=imu_segments,
        start_s=0.0,
        end_s=1000.0,
        output_file=comparison_file,
    )


    # Time in minutes
    time = result["TimeSeconds"].to_numpy() / 60.0

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(14, 8),
        sharex=True,
    )

    axes[0].plot(
        time,
        result["YawRateRadPerSec"],
        linewidth=0.4,
        alpha=0.35,
        label="Corrected gyroscope",
    )

    axes[0].plot(
        time,
        result["YawRateSmoothedRadPerSec"],
        linewidth=1.2,
        label="Smoothed yaw rate",
    )

    axes[0].set_ylabel("Yaw rate [rad/s]")
    axes[0].set_title("IMU yaw rate")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(
        time,
        curvature,
        linewidth=1.0,
    )

    axes[1].axhline(
        0.0,
        color="black",
        linewidth=0.8,
    )

    axes[1].set_ylabel("Curvature [1/m]")
    axes[1].set_xlabel("Elapsed time [min]")
    axes[1].set_title("Preliminary IMU curvature")
    axes[1].grid(True)

    plt.tight_layout()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        OUTPUT_DIR / "imu_curvature_diagnostics.png"
    )

    fig.savefig(
        output_file,
        dpi=200,
        bbox_inches="tight",
    )

    print()
    print(f"Figure saved to: {output_file}")

    plt.show()

    valid = (
            result["ChainageMeters"].notna()
            & result["CurvaturePerMeter"].notna()
    )

    section = result.loc[
        valid
        & result["ChainageMeters"].between(0.0, 1000.0)
        ]

    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(
        section["ChainageMeters"],
        section["CurvaturePerMeter"],
        linewidth=0.7,
    )

    ax.axhline(
        0.0,
        color="black",
        linewidth=0.8,
    )

    ax.set_xlabel("GNSS trajectory chainage [m]")
    ax.set_ylabel("IMU curvature [1/m]")
    ax.set_title("IMU-derived track curvature")
    ax.grid(True)

    plt.tight_layout()

    # Save figure
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = OUTPUT_DIR / "imu_curvature_chainage.png"

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    print()
    print(f"Figure saved to: {output_file}")

    plt.show()

    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(
        result["ChainageMeters"],
        result["CurvaturePerMeter"],
        color="lightgray",
        linewidth=0.5,
        label="Original IMU curvature",
    )

    ax.plot(
        imu_profile["ChainageMeters"],
        imu_profile["CurvaturePerMeter"],
        color="tab:blue",
        linewidth=1.5,
        label="Resampled IMU curvature",
    )

    ax.axhline(
        0.0,
        color="black",
        linewidth=0.8,
    )

    ax.set_xlim(0.0, 1000.0)
    ax.set_xlabel("GNSS trajectory chainage [m]")
    ax.set_ylabel("Curvature [1/m]")
    ax.set_title("Spatially resampled IMU curvature")
    ax.grid(True)
    ax.legend()

    fig.tight_layout()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
            OUTPUT_DIR / "imu_curvature_resampled.png"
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