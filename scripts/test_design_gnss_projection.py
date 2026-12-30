"""Project an existing GNSS Trajectory onto the short LandXML design alignment."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator

from src.io.gnss_logger_reader import GnssLoggerReader
from src.io.landxml_reader import read_landxml
from src.processing.trajectory_builder import TrajectoryBuilder

from src.geometry.imu_curvature import (
    estimate_curvature_imu, resample_imu_curvature, imu_to_curvature_profile,
)
from src.processing.imu_synchronization import synchronize_gyro_gnss
from src.processing.imu_chainage import assign_imu_chainage

def build_station_mapping(trajectory, design, segment_id, max_offset=3.0,
                          end_margin=0.5, max_station_step=15.0):
    """Return GNSS chainage -> design station interpolator for one segment.

    Rejects distant points and projections clamped to design endpoints.
    Checks strict monotonicity: no silent sorting of a reversed run.
    """
    mask = trajectory.segment_id == segment_id
    if not np.any(mask):
        raise ValueError(f'No observations in segment {segment_id}')
    points = trajectory.coordinates[mask]
    distance = trajectory.distance[mask]
    projection = design.alignment.project_points(points)
    station = design.to_stations(projection.chainages)
    gnss_valid = (
            (projection.distances <= max_offset)
            & (projection.chainages > end_margin)
            & (projection.chainages < design.alignment.length - end_margin)
    )
    x, y = distance[gnss_valid], station[gnss_valid]
    if len(x) < 3:
        raise ValueError('Too few GNSS control points near the design alignment')
    dx, dy = np.diff(x), np.diff(y)

    print()
    print("Station mapping diagnostics")
    print("---------------------------")

    print(f"GNSS points: {len(x)}")

    print(
        f"GNSS chainage: "
        f"{x[0]:.3f} -> {x[-1]:.3f} m"
    )

    print(
        f"Design station: "
        f"{y[0]:.3f} -> {y[-1]:.3f} m"
    )

    print(
        f"Positive station steps: "
        f"{np.sum(dy > 0)}"
    )

    print(
        f"Negative station steps: "
        f"{np.sum(dy < 0)}"
    )

    print(
        f"Zero station steps: "
        f"{np.sum(dy == 0)}"
    )

    print(
        f"Station step min/max: "
        f"{dy.min():+.3f} / {dy.max():+.3f} m"
    )

    negative_indices = np.flatnonzero(dy < 0)

    print()
    print("Negative station steps")
    print("----------------------")

    for i in negative_indices:

        print(
            f"\nStep {i} -> {i + 1}"
        )

        print(
            f"GNSS chainage: "
            f"{x[i]:.3f} -> {x[i + 1]:.3f} m "
            f"(delta={dx[i]:+.3f} m)"
        )

        print(
            f"Design station: "
            f"{y[i]:.3f} -> {y[i + 1]:.3f} m "
            f"(delta={dy[i]:+.3f} m)"
        )

        print()
        print("Surrounding points:")

        first = max(0, i - 2)
        last = min(len(x), i + 4)

        for j in range(first, last):
            marker = " <--" if j in (i, i + 1) else ""

            print(
                f"{j:3d} "
                f"GNSS={x[j]:9.3f} m  "
                f"Design={y[j]:9.3f} m"
                f"{marker}"
            )

    if np.any(dx <= 0):
        raise ValueError('Non-increasing GNSS chainage: remove stationary/duplicate points')
    if np.any(dy <= 0):
        raise ValueError('Design stations are not increasing: check direction or projection')
    large_steps = np.flatnonzero(
        dy > max_station_step
    )

    if len(large_steps) > 0:

        print()
        print("Large design-station steps")
        print("--------------------------")

        for i in large_steps:
            print(
                f"Step {i:3d} -> {i + 1:3d}: "
                f"GNSS={dx[i]:7.3f} m, "
                f"Design={dy[i]:7.3f} m, "
                f"Scale={dy[i] / dx[i]:.6f}"
            )
    return PchipInterpolator(x, y, extrapolate=False), (x, y)



def plot_comparison(
    gnss_stations,
    gnss_offsets,
    gnss_speed,
    gnss_accuracy,
    station_difference,
    design,
    imu_station,
    imu_curvature,
    output_file,
):

    s = np.linspace(
        0.0,
        design.alignment.length,
        2500,
    )

    design_station = design.to_stations(s)

    design_k = np.array([
        design.alignment.curvature(float(v))
        for v in s
    ])

    fig, axes = plt.subplots(
        5,
        1,
        figsize=(13, 15),
        sharex=True,
    )

    ax1, ax2, ax3, ax4, ax5 = axes

    # 1. GNSS offset
    ax1.scatter(
        gnss_stations,
        gnss_offsets,
        s=18,
        label="GNSS offset",
    )

    ax1.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax1.set_ylabel("Signed offset [m]")
    ax1.legend()
    ax1.grid(True)

    # 2. Curvature
    ax2.plot(
        design_station,
        design_k,
        label="Design curvature",
        linewidth=2,
    )

    ax2.plot(
        imu_station,
        imu_curvature,
        label="IMU curvature",
        alpha=0.8,
    )

    ax2.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax2.set_ylabel("Curvature [1/m]")
    ax2.legend()
    ax2.grid(True)

    # 3. GNSS speed
    ax3.scatter(
        gnss_stations,
        gnss_speed,
        s=18,
        label="GNSS speed",
    )

    ax3.axhline(
        1.0,
        color="red",
        linestyle="--",
        linewidth=1,
        label="Minimum IMU speed",
    )

    ax3.set_ylabel("Speed [m/s]")
    ax3.legend()
    ax3.grid(True)

    # 4. GNSS accuracy
    ax4.scatter(
        gnss_stations,
        gnss_accuracy,
        s=18,
        label="GNSS accuracy",
    )

    ax4.axhline(
        MAX_GNSS_ACCURACY,
        color="red",
        linestyle="--",
        linewidth=1,
        label="Accuracy threshold",
    )

    ax4.set_ylabel("GNSS accuracy [m]")
    ax4.legend()
    ax4.grid(True)

    # 5. Station difference
    ax5.scatter(
        gnss_stations,
        station_difference,
        s=18,
        label="Design - GNSS chainage",
    )

    ax5.axhline(
        0.0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax5.set_xlabel("Design station [m]")
    ax5.set_ylabel("Station difference [m]")

    ax5.legend()
    ax5.grid(True)

    fig.tight_layout()

    fig.savefig(
        output_file,
        dpi=200,
    )

    plt.show()




ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / 'data/raw/gnss_log_2026_05_29_16_00_11.txt'
LANDXML_FILE = ROOT / 'data/plans/tervezett_tengely_v4.xml'
OUTPUT_DIR = ROOT / 'data/results'
OUTPUT_FILE = OUTPUT_DIR / 'gnss_design_projection.csv'
MAX_GNSS_ACCURACY = 0.2
MAX_OFFSET = 20.0
END_MARGIN = 0.5


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = GnssLoggerReader(DATA_FILE).read()

    fixes = data["Fix"]

    gps_fixes = fixes[
        fixes["Provider"].astype(str).str.lower() == "gps"
        ].copy()

    print()
    print("GNSS Fix filtering")
    print("------------------")

    print(f"Original Fix records: {len(fixes)}")
    print(f"GPS records:          {len(gps_fixes)}")

    trajectory = TrajectoryBuilder(
        max_accuracy=MAX_GNSS_ACCURACY,
        max_time_gap=5.0,
        max_distance_gap=50.0,
    ).build(gps_fixes)

    design = read_landxml(LANDXML_FILE)

    # The Trajectory already contains projected EOV (easting, northing).
    # Use the existing projection method, without duplicating GNSS processing.
    points = trajectory.coordinates
    projection = design.alignment.project_points(points)
    stations = design.to_stations(projection.chainages)

    # This is a truncated alignment. Discard points whose nearest point is
    # an endpoint, and points too far from the design alignment.
    gnss_valid = (
        (projection.distances <= MAX_OFFSET)
        & (projection.chainages > END_MARGIN)
        & (projection.chainages < design.alignment.length - END_MARGIN)
    )



    print()
    print("Trajectory segments")
    print("-------------------")

    for segment_id in np.unique(trajectory.segment_id):
        seg = trajectory.get_segment(segment_id)

        print(
            f"Segment {segment_id}: "
            f"{seg.distance[0]:.3f} - "
            f"{seg.distance[-1]:.3f} m, "
            f"{seg.size} points"
        )


    synchronized = synchronize_gyro_gnss(
        gyro=data["UncalGyro"],
        fixes=gps_fixes,
        max_accuracy=MAX_GNSS_ACCURACY,
        mock_only=True,
    )

    imu = estimate_curvature_imu(
        synchronized=synchronized,
        min_speed=1.0,
        smoothing_seconds=0.2,
        gyro_axis="Z",
        gyro_sign=1.0,
    )

    all_imu_stations = []
    all_imu_curvatures = []
    all_imu_chainages = []

    for segment_id in np.unique(trajectory.segment_id):
        segment = trajectory.get_segment(
            int(segment_id)
        )

        try:
            mapping, control_points = build_station_mapping(
                trajectory=trajectory,
                design=design,
                segment_id=int(segment_id),
                max_offset=3.0,
            )

        except ValueError as exc:

            print(
                f"Segment {segment_id}: "
                f"skipped ({exc})"
            )

            continue

        # ---------------------------------------
        # Station mapping diagnostics
        # ---------------------------------------

        gnss_s, design_s = control_points

        scale = (
            np.diff(design_s)
            / np.diff(gnss_s)
        )

        print(
            f"Segment {segment_id}: "
            f"{len(gnss_s)} control points, "
            f"GNSS {gnss_s[0]:.3f}-{gnss_s[-1]:.3f} m, "
            f"Design {design_s[0]:.3f}-{design_s[-1]:.3f} m, "
            f"scale median={np.median(scale):.6f}, "
            f"range={np.min(scale):.6f}-{np.max(scale):.6f}"
        )

        start_s = float(segment.distance[0])
        end_s = float(segment.distance[-1])

        # IMU chainage assignment for this segment
        imu_segment = assign_imu_chainage(
            imu=imu,
            fixes=gps_fixes,
            trajectory=trajectory,
            segment_id=int(segment_id),
            max_accuracy=MAX_GNSS_ACCURACY,
            max_time_gap=5.0,
        )

        imu_profile = resample_imu_curvature(
            imu=imu_segment,
            start_s=start_s,
            end_s=end_s,
            step=1.0,
            smoothing_length=0.5,
            min_samples=3,
            max_gap=10.0,
        )

        curvature_profile = imu_to_curvature_profile(
            imu_profile
        )



        imu_stations = mapping(
            curvature_profile.distance
        )

        all_imu_stations.append(
            imu_stations
        )

        all_imu_curvatures.append(
            curvature_profile.curvature
        )

        all_imu_chainages.append(
            curvature_profile.distance
        )

        all_imu_stations.append(
            np.array([np.nan])
        )

        all_imu_curvatures.append(
            np.array([np.nan])
        )

        all_imu_chainages.append(
            np.array([np.nan])
        )

    imu_design_stations = np.concatenate(
        all_imu_stations
    )

    imu_curvature = np.concatenate(
        all_imu_curvatures
    )

    print()
    print("IMU station coverage diagnostics")
    print("--------------------------------")

    imu_s = np.concatenate(
        all_imu_chainages
    )
    imu_k = imu_curvature

    print(
        f"IMU chainage range: "
        f"{np.nanmin(imu_s):.3f} - {np.nanmax(imu_s):.3f} m"
    )

    print(
        f"IMU samples: {len(imu_s)}"
    )

    print(
        f"Valid IMU curvature: "
        f"{np.isfinite(imu_k).sum()}"
    )

    print(
        f"Valid mapped stations: "
        f"{np.isfinite(imu_design_stations).sum()}"
    )

    imu_valid = (
            np.isfinite(imu_design_stations)
            & np.isfinite(imu_k)
    )

    if np.any(imu_valid):
        print(
            f"Plotted IMU station range: "
            f"{imu_design_stations[imu_valid].min():.3f} - "
            f"{imu_design_stations[imu_valid].max():.3f} m"
        )




    result = pd.DataFrame({
        'timestamp': trajectory.timestamp[gnss_valid],
        'segment_id': trajectory.segment_id[gnss_valid],
        'gnss_distance_m': trajectory.distance[gnss_valid],
        'eov_y': trajectory.e[gnss_valid],
        'eov_x': trajectory.n[gnss_valid],
        'height_m': trajectory.h[gnss_valid],
        'accuracy_m': trajectory.accuracy[gnss_valid],
        'speed_m_s': trajectory.speed[gnss_valid],
        'design_chainage_m': projection.chainages[gnss_valid],
        'design_station_m': stations[gnss_valid],
        'design_offset_m': projection.residuals[gnss_valid],
        'design_distance_m': projection.distances[gnss_valid],
        'design_foot_y': projection.coordinates[gnss_valid, 0],
        'design_foot_x': projection.coordinates[gnss_valid, 1],
        'design_element_index': projection.element_indices[gnss_valid] + 1,
    })
    result.to_csv(OUTPUT_FILE, index=False)

    print('GNSS projection onto design alignment')
    print('------------------------------------')
    print(f'Design: {design.name}')
    print(f'Design stations: {design.station_start:.3f} - '
          f'{design.station_start + design.xml_chainages[-1]:.3f} m')
    print(f'Trajectory observations: {trajectory.size}')
    print(f'Accepted observations: {len(result)}')
    if not result.empty:
        offset = result['design_offset_m'].to_numpy()
        print(f'Observed stations: {result.design_station_m.min():.3f} - '
              f'{result.design_station_m.max():.3f} m')
        print(f'Offset mean: {offset.mean():+.3f} m')
        print(f'Offset RMS: {np.sqrt(np.mean(offset**2)):.3f} m')
        print(f'Offset min/max: {offset.min():+.3f} / {offset.max():+.3f} m')
        print('Observations per element:')
        print(result.design_element_index.value_counts().sort_index().to_string())
    print(f'CSV: {OUTPUT_FILE}')

    gnss_chainage = trajectory.distance[gnss_valid]
    design_station = stations[gnss_valid]

    # Difference between design station and GNSS chainage
    station_difference = (
        design_station - gnss_chainage
    )

    # Remove constant station offset using the median
    station_difference -= np.median(
        station_difference
    )

    plot_comparison(
        gnss_stations=stations[gnss_valid],
        gnss_offsets=projection.residuals[gnss_valid],
        gnss_speed=trajectory.speed[gnss_valid],
        gnss_accuracy=trajectory.accuracy[gnss_valid],
        station_difference=station_difference,
        design=design,
        imu_station=imu_design_stations,
        imu_curvature=imu_curvature,
        output_file=(
                OUTPUT_DIR
                / "gnss_design_imu_comparison.png"
        ),
    )

if __name__ == '__main__':
    main()
