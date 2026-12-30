"""GNSS/IMU-supported track alignment fitting and optional simplification."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from src.io.gnss_logger_reader import GnssLoggerReader
from src.processing.trajectory_builder import TrajectoryBuilder
from src.processing.imu_synchronization import synchronize_gyro_gnss
from src.processing.imu_chainage import assign_imu_chainage
from src.geometry.imu_curvature import (
    estimate_curvature_imu, resample_imu_curvature, imu_to_curvature_profile,
)
from src.processing.curvature_segmentation import segment_curvature
from src.fitting.adaptive_fit import adaptive_fit
from src.fitting.initial_alignment import build_initial_alignment
from src.fitting.alignment_fit import fit_alignment
from src.fitting.alignment_simplification import simplify_alignment
from src.fitting.adaptive_fit import fit_clothoid

from src.io.dxf_writer import write_alignment_dxf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "raw" / "gnss_log_2026_05_29_16_00_11.txt"
OUTPUT_DIR = PROJECT_ROOT / "data" / "results"
SEGMENT_ID = 0
START_S = 0.0
END_S = 2000.0  # None: entire trajectory segment
MAX_GNSS_ACCURACY = 0.20

RUN_SIMPLIFICATION = True
SIMPLIFICATION_MAX_PASSES = 5  # Accepted merges, not optimization attempts
SAVE_DIAGNOSTICS = True
SHOW_FIGURES = False
DIAGNOSTIC_START_S = 1000.0  # Fitted-alignment chainage
DIAGNOSTIC_END_S = 1300.0
DETAIL_START_S = 1050.0
DETAIL_END_S = 1250.0


def print_alignment_elements(alignment, title="Fitted geometric elements"):
    print(f"\n{title}\n" + "-" * len(title))
    for i, element in enumerate(alignment.elements):
        print(f"{i:3d} {element.element_type:5s} "
              f"L={element.length:9.3f} m "
              f"k={element.curvature:+.7f} 1/m "
              f"R={element.radius:9.2f} m")


def print_alignment_statistics(alignment, projection, title="Alignment residual statistics"):
    distances = projection.distances
    chainages = projection.chainages
    endpoint_mask = (chainages <= 1e-6) | (chainages >= alignment.length - 1e-6)
    interior_mask = ~endpoint_mask
    ds = np.diff(chainages)
    print(f"\n{title}\n" + "-" * len(title))
    print(f"Elements: {alignment.element_count}")
    print(f"Median distance: {np.median(distances)*100:.2f} cm")
    print(f"95th percentile: {np.percentile(distances, 95)*100:.2f} cm")
    print(f"Maximum distance: {np.max(distances)*100:.2f} cm")
    print(f"Overall RMS: {np.sqrt(np.mean(distances**2))*100:.2f} cm")
    if np.any(interior_mask):
        print(f"Interior RMS: {np.sqrt(np.mean(distances[interior_mask]**2))*100:.2f} cm")
    print(f"Endpoint projections: {np.sum(endpoint_mask)}")
    if np.any(endpoint_mask):
        print(f"Maximum endpoint distance: {np.max(distances[endpoint_mask]):.3f} m")
    print(f"Non-monotonic projections: {np.sum(ds < -0.01)}")
    if len(ds):
        print(f"Minimum chainage difference: {np.min(ds):.3f} m")


def finish_figure(fig, output_file):
    fig.tight_layout()
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    if SHOW_FIGURES:
        plt.show()
    plt.close(fig)
    print(f"Figure saved to: {output_file}")


def plot_alignment(points, alignment, projection, output_file, label):
    ss = np.linspace(0.0, alignment.length, 1500)
    xy = np.array([alignment.position(float(s)) for s in ss])
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    axes[0].plot(points[:, 0], points[:, 1], ".", markersize=4, label="GNSS observations")
    axes[0].plot(xy[:, 0], xy[:, 1], "-", linewidth=1.5, label=f"{label} alignment")
    axes[0].set_aspect("equal")
    axes[0].set_xlabel("EOV Easting [m]")
    axes[0].set_ylabel("EOV Northing [m]")
    axes[0].set_title(f"GNSS track alignment fitting: {label}")
    axes[0].legend()
    axes[0].grid(True)
    axes[1].plot(projection.chainages, projection.residuals * 100.0, ".", markersize=4)
    axes[1].axhline(0.0, color="black", linewidth=0.5)
    axes[1].set_xlabel("Alignment chainage [m]")
    axes[1].set_ylabel("Signed residual [cm]")
    axes[1].set_title("GNSS alignment residuals")
    axes[1].grid(True)
    finish_figure(fig, output_file)


def estimate_chainage_offset(gnss_chainages, fitted_chainages):
    """Robust constant offset, diagnostic only; not a chainage transformation."""
    difference = np.asarray(fitted_chainages) - np.asarray(gnss_chainages)
    valid = np.isfinite(difference)
    if np.count_nonzero(valid) < 3:
        return 0.0
    return float(np.median(difference[valid]))


def plot_curvature_diagnostics(profile, alignment, projection, output_file,
                               chainage_offset, start_s, end_s, label):
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    axes[0].plot(profile.distance + chainage_offset, profile.curvature,
                 ".-", markersize=2, linewidth=0.8, label="IMU curvature (approx. aligned)")
    axes[0].set_ylabel("Curvature [1/m]")
    axes[0].set_title(f"IMU-derived curvature (offset {chainage_offset:+.2f} m)")
    axes[0].legend()
    axes[0].grid(True)
    for i, element in enumerate(alignment.elements):
        a, b = alignment.chainages[i:i+2]
        axes[1].plot([a, b], [element.curvature] * 2, color="tab:orange", linewidth=2)
        axes[1].axvline(b, color="gray", linestyle=":", linewidth=0.7)
    axes[1].set_ylabel("Curvature [1/m]")
    axes[1].set_title(f"{label} alignment curvature")
    axes[1].grid(True)
    axes[2].plot(projection.chainages, projection.residuals * 100.0,
                 ".", markersize=4, label="GNSS residual")
    axes[2].axhline(0.0, color="black", linewidth=0.7)
    axes[2].set_ylabel("Residual [cm]")
    axes[2].set_xlabel("Fitted alignment chainage [m]")
    axes[2].set_title("Signed GNSS residuals")
    axes[2].legend()
    axes[2].grid(True)
    axes[2].set_xlim(start_s, end_s)
    finish_figure(fig, output_file)


def plot_alignment_detail(points, alignment, projection, output_file,
                          start_s, end_s, label):
    start_s = max(0.0, start_s)
    end_s = min(alignment.length, end_s)
    if end_s <= start_s:
        return
    mask = (projection.chainages >= start_s) & (projection.chainages <= end_s)
    ss = np.linspace(start_s, end_s, 1000)
    xy = np.array([alignment.position(float(s)) for s in ss])
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.scatter(points[mask, 0], points[mask, 1], s=30,
               color="tab:blue", label="GNSS observations", zorder=3)
    ax.plot(xy[:, 0], xy[:, 1], color="tab:orange", linewidth=2,
            label=f"{label} alignment", zorder=2)
    for point, projected in zip(points[mask], projection.coordinates[mask]):
        ax.plot([point[0], projected[0]], [point[1], projected[1]],
                color="gray", linewidth=0.8, alpha=0.7)
    for i, s in enumerate(alignment.chainages):
        if start_s <= s <= end_s:
            position = alignment.position(float(s))
            ax.scatter(position[0], position[1], marker="x", s=80, color="red", zorder=4)
            ax.annotate(f"E{i}\n{s:.1f} m", xy=position, xytext=(5, 5),
                        textcoords="offset points", fontsize=8, color="red")
    ax.set_aspect("equal")
    ax.set_xlabel("EOV Easting [m]")
    ax.set_ylabel("EOV Northing [m]")
    ax.set_title(f"{label} alignment detail ({start_s:.0f}-{end_s:.0f} m)")
    ax.legend()
    ax.grid(True)
    finish_figure(fig, output_file)


def plot_chainage_consistency(gnss_chainages, projection, output_file, label):
    difference = projection.chainages - gnss_chainages
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(gnss_chainages, difference, ".-", markersize=3)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xlim(DIAGNOSTIC_START_S, DIAGNOSTIC_END_S)
    ax.set_xlabel("Original GNSS chainage [m]")
    ax.set_ylabel("Fitted - GNSS chainage [m]")
    ax.set_title(f"Chainage consistency: {label}")
    ax.grid(True)
    finish_figure(fig, output_file)


def export_model(label, alignment, points, gnss_chainages, curvature_profile):
    projection = alignment.project_points(points)
    prefix = f"alignment_{label}_segment_{SEGMENT_ID}"
    print_alignment_statistics(alignment, projection, title=f"{label.capitalize()} alignment statistics")
    plot_alignment(points, alignment, projection, OUTPUT_DIR / f"{prefix}.png", label)
    dxf_file = OUTPUT_DIR / f"{prefix}.dxf"
    write_alignment_dxf(file_path=dxf_file, points=points,
                        alignment=alignment, sampling_step=0.5)
    print(f"DXF saved to: {dxf_file}")
    if SAVE_DIAGNOSTICS:
        offset = estimate_chainage_offset(gnss_chainages, projection.chainages)
        print(f"{label} median chainage offset (diagnostic only): {offset:+.2f} m")
        plot_chainage_consistency(gnss_chainages, projection,
                                  OUTPUT_DIR / f"chainage_consistency_{label}.png", label)
        plot_curvature_diagnostics(curvature_profile, alignment, projection,
                                   OUTPUT_DIR / f"curvature_diagnostics_{label}.png",
                                   offset, DIAGNOSTIC_START_S, DIAGNOSTIC_END_S, label)
        plot_alignment_detail(points, alignment, projection,
                              OUTPUT_DIR / f"alignment_detail_{label}.png",
                              DETAIL_START_S, DETAIL_END_S, label)
    return projection


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = GnssLoggerReader(DATA_FILE).read()
    trajectory = TrajectoryBuilder(
        max_accuracy=MAX_GNSS_ACCURACY,
        max_time_gap=5.0,
        max_distance_gap=30.0,
    ).build(data["Fix"])
    segment = trajectory.get_segment(SEGMENT_ID)
    start_s = START_S
    end_s = segment.length if END_S is None else END_S
    if not (segment.distance[0] <= start_s < end_s <= segment.distance[-1]):
        raise ValueError("Selected interval is outside the trajectory segment")

    synchronized = synchronize_gyro_gnss(
        gyro=data["UncalGyro"],
        fixes=data["Fix"],
        max_accuracy=MAX_GNSS_ACCURACY,
        mock_only=True,
    )
    imu = estimate_curvature_imu(synchronized=synchronized, min_speed=1.0,
                                 smoothing_seconds=0.5, gyro_axis="Z", gyro_sign=1.0)
    imu = assign_imu_chainage(imu=imu, fixes=data["Fix"], trajectory=trajectory,
                              segment_id=SEGMENT_ID, max_accuracy=0.20, max_time_gap=5.0)
    imu_profile = resample_imu_curvature(imu=imu, start_s=start_s, end_s=end_s,
                                         step=1.0, smoothing_length=1.0,
                                         min_samples=3, max_gap=10.0)
    curvature_profile = imu_to_curvature_profile(imu_profile)
    segments = segment_curvature(
        profile=curvature_profile,
        straight_threshold=0.0005,
        min_segment_length=20.0,
        penalty=0.00001,
        clothoid_penalty=0.000001,
        max_gap_length=30.0,
    )
    print(f"\nIMU curvature segmentation: {len(segments)} segments")
    print("-" * 85)

    for i, seg in enumerate(segments):

        if seg.segment_type == "clothoid":

            print(
                f"{i:3d} "
                f"{seg.start_distance:8.1f} - "
                f"{seg.end_distance:8.1f} m "
                f"{seg.segment_type:10s} "
                f"k0={seg.start_curvature:+.7f} "
                f"k1={seg.end_curvature:+.7f}"
            )

        else:

            print(
                f"{i:3d} "
                f"{seg.start_distance:8.1f} - "
                f"{seg.end_distance:8.1f} m "
                f"{seg.segment_type:10s} "
                f"k={seg.mean_curvature:+.7f}"
            )

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        curvature_profile.distance,
        curvature_profile.curvature,
        ".",
        markersize=2,
        color="gray",
        alpha=0.5,
        label="IMU curvature",
    )

    for seg in segments:

        ss = np.linspace(
            seg.start_distance,
            seg.end_distance,
            100,
        )

        if seg.segment_type == "clothoid":

            kk = np.linspace(
                seg.start_curvature,
                seg.end_curvature,
                100,
            )

            color = "red"

        else:

            kk = np.full_like(
                ss,
                seg.mean_curvature,
            )

            color = (
                "green"
                if seg.segment_type == "line"
                else "blue"
            )

        ax.plot(
            ss,
            kk,
            color=color,
            linewidth=2,
        )

    ax.set_xlabel("Chainage [m]")
    ax.set_ylabel("Curvature [1/m]")
    ax.set_title("IMU curvature segmentation with clothoids")
    ax.grid(True)

    finish_figure(
        fig,
        OUTPUT_DIR / "imu_clothoid_segmentation.png",
    )


    trajectory_segment = trajectory.get_segment(SEGMENT_ID)

    s = trajectory_segment.distance
    points = trajectory_segment.coordinates

    mask = (
            (s >= 370.0)
            & (s <= 480.0)
    )

    local_points = points[mask]
    local_chainages = s[mask]

    print(
        f"Local GNSS observations: {len(local_points)}"
    )

    return

    for seg in segments:

        if seg.segment_type != "clothoid":
            continue

        if not (
            seg.start_distance < 460.0
            and seg.end_distance > 390.0
        ):
            continue

        mask = (
            (s >= seg.start_distance)
            & (s < seg.end_distance)
        )

        point_count = int(np.sum(mask))

        print(
            f"Clothoid candidate: "
            f"{seg.start_distance:.1f} - "
            f"{seg.end_distance:.1f} m, "
            f"GNSS points: {point_count}"
        )

        if point_count < 6:
            print("  Skipped: insufficient GNSS points")
            continue

        fitted = fit_clothoid(
            points=points[mask],
            chainages=s[mask],
            start_distance=seg.start_distance,
            end_distance=seg.end_distance,
            initial_start_curvature=seg.start_curvature,
            initial_end_curvature=seg.end_curvature,
        )

        print(
            f"\nClothoid fit "
            f"{seg.start_distance:.1f}-"
            f"{seg.end_distance:.1f} m"
        )

        print(
            f"RMS={fitted.rms:.4f} m "
            f"max={fitted.max_residual:.4f} m "
            f"k0={fitted.start_curvature:+.7f} "
            f"k1={fitted.end_curvature:+.7f}"
        )

    return



    fitted_elements = adaptive_fit(trajectory=trajectory, segments=segments,
                                   segment_id=SEGMENT_ID, max_rms=0.10,
                                   min_length=30.0, min_points=6, max_depth=5)
    print(f"GNSS-fitted elements: {len(fitted_elements)}")
    mask = (segment.distance >= start_s) & (segment.distance <= end_s)
    points = segment.coordinates[mask]
    gnss_chainages = segment.distance[mask]
    if len(points) < 10:
        raise ValueError("Insufficient GNSS observations")
    initial_alignment = build_initial_alignment(
        trajectory=trajectory, fitted_elements=fitted_elements,
        curvature_segments=segments, segment_id=SEGMENT_ID,
        start_distance=start_s, end_distance=end_s,
    )
    result = fit_alignment(points=points, initial_alignment=initial_alignment,
                           min_element_length=10.0, max_curvature=0.05,
                           f_scale=0.05, max_nfev=2000,
                           start_position_sigma=0.10,
                           min_length_factor=0.9, max_length_factor=1.1)
    print("\nAlignment fitting\n-----------------")
    print(f"Success: {result.success}; Message: {result.message}")
    print(f"GNSS points: {len(points)}")
    print(f"Initial elements: {initial_alignment.element_count}")
    print(f"Final elements: {result.alignment.element_count}")
    print(f"Initial RMS: {result.initial_rms*100:.2f} cm")
    print(f"Final RMS: {result.final_rms*100:.2f} cm")
    print_alignment_elements(result.alignment, "Original optimized elements")
    original_projection = export_model("original", result.alignment, points,
                                       gnss_chainages, curvature_profile)

    if RUN_SIMPLIFICATION:
        simplified = simplify_alignment(
            alignment=result.alignment,
            points=points,
            max_rms=0.07,
            max_max_increase=0.05,
            max_rms_increase=0.01,
            max_passes=5,
            max_candidates=3,
            prefilter_rms_factor=2.0,
        )
        print_alignment_elements(simplified, "Simplified optimized elements")
        simplified_projection = export_model("simplified", simplified, points,
                                             gnss_chainages, curvature_profile)
        print("\nComparison\n----------")
        for name, a, p in (("Original", result.alignment, original_projection),
                           ("Simplified", simplified, simplified_projection)):
            print(f"{name:10s} elements={a.element_count:3d} "
                  f"RMS={np.sqrt(np.mean(p.distances**2))*100:.2f} cm "
                  f"max={np.max(p.distances)*100:.2f} cm "
                  f"non-monotonic={np.sum(np.diff(p.chainages) < -0.01)}")


if __name__ == "__main__":
    main()
