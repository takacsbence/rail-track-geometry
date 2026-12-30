"""Compare local circular and clothoid alignment models."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt

from src.io.gnss_logger_reader import GnssLoggerReader
from src.processing.trajectory_builder import TrajectoryBuilder

from src.models.alignment import (
    AlignmentElement,
    TrackAlignment,
)

from src.fitting.alignment_fit import (
    fit_alignment,
    fit_alignment_g2,
)

from src.io.dxf_writer import write_alignment_dxf

from src.processing.imu_synchronization import synchronize_gyro_gnss
from src.processing.imu_chainage import assign_imu_chainage

from src.geometry.imu_curvature import (
    estimate_curvature_imu,
    resample_imu_curvature,
    imu_to_curvature_profile,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "gnss_log_2026_05_29_16_00_11.txt"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "results"

SEGMENT_ID = 0

START_S = 0
END_S = 500

# Initial curvature estimate from IMU
INITIAL_CURVATURE = -0.0013

MODELS = ["LAL", "LCCL", "LCACL"]

MAX_GNSS_ACCURACY = 0.20

def load_local_imu_profile():

    data = GnssLoggerReader(DATA_FILE).read()

    trajectory = TrajectoryBuilder(
        max_accuracy=MAX_GNSS_ACCURACY,
        max_time_gap=5.0,
        max_distance_gap=30.0,
    ).build(data["Fix"])

    synchronized = synchronize_gyro_gnss(
        gyro=data["UncalGyro"],
        fixes=data["Fix"],
        max_accuracy=MAX_GNSS_ACCURACY,
        mock_only=True,
    )

    imu = estimate_curvature_imu(
        synchronized=synchronized,
        min_speed=1.0,
        smoothing_seconds=0.5,
        gyro_axis="Z",
        gyro_sign=1.0,
    )

    imu = assign_imu_chainage(
        imu=imu,
        fixes=data["Fix"],
        trajectory=trajectory,
        segment_id=SEGMENT_ID,
        max_accuracy=0.20,
        max_time_gap=5.0,
    )

    imu_profile = resample_imu_curvature(
        imu=imu,
        start_s=START_S,
        end_s=END_S,
        step=1.0,
        smoothing_length=1.0,
        min_samples=3,
        max_gap=10.0,
    )

    return imu_to_curvature_profile(imu_profile)

def plot_imu_model_curvature(
    imu_profile,
    results,
):
    """
    Compare IMU-derived curvature with fitted
    local alignment curvature profiles.
    """

    fig, ax = plt.subplots(
        figsize=(14, 6)
    )

    # IMU curvature
    ax.plot(
        imu_profile.distance,
        imu_profile.curvature,
        ".",
        color="gray",
        markersize=3,
        alpha=0.6,
        label="IMU curvature",
    )

    # Fitted alignment curvature
    for item in results:

        alignment = item["alignment"]

        local_s = np.linspace(
            0.0,
            alignment.length,
            1000,
        )

        chainage_offset = 15.254

        global_s = (
                START_S
                + local_s
                + chainage_offset
        )

        model_curvature = np.array([
            alignment.curvature(float(s))
            for s in local_s
        ])

        ax.plot(
            global_s,
            model_curvature,
            linewidth=2,
            label=item["model"],
        )

    ax.set_xlim(
        START_S,
        END_S,
    )

    ax.set_xlabel("GNSS chainage [m]")
    ax.set_ylabel("Curvature [1/m]")

    ax.set_title(
        "IMU curvature vs fitted alignment curvature"
    )

    ax.legend()
    ax.grid(True)

    fig.tight_layout()

    output = (
        OUTPUT_DIR
        / "local_imu_model_curvature.png"
    )

    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Curvature comparison saved: {output}"
    )


def test_cac_minimum_length_sensitivity(
    points,
    start,
    heading,
):
    """
    Test sensitivity of CAC geometry to
    minimum allowed element length.
    """

    minimum_lengths = [
        5.0,
        10.0,
        15.0,
        20.0,
    ]

    print("\nCAC minimum length sensitivity")
    print("------------------------------")

    print(
        f"{'Min L':>8s}"
        f"{'L1':>10s}"
        f"{'Larc':>10s}"
        f"{'L2':>10s}"
        f"{'Radius':>12s}"
        f"{'RMS [cm]':>12s}"
    )

    for min_length in minimum_lengths:

        initial = create_initial_alignment(
            "CAC",
            start,
            heading,
        )

        result = fit_alignment_g2(
            points=points,
            initial_alignment=initial,
            mode="CAC",
            min_element_length=min_length,
            max_curvature=0.05,
            f_scale=0.05,
            max_nfev=1000,
            start_position_sigma=1.0,
        )

        alignment = result.alignment

        l1 = alignment.elements[0].length
        la = alignment.elements[1].length
        l2 = alignment.elements[2].length

        radius = alignment.elements[1].radius

        print(
            f"{min_length:8.1f}"
            f"{l1:10.3f}"
            f"{la:10.3f}"
            f"{l2:10.3f}"
            f"{radius:12.2f}"
            f"{result.final_rms * 100:12.3f}"
        )

def load_local_points():

    data = GnssLoggerReader(DATA_FILE).read()

    trajectory = TrajectoryBuilder(
        max_accuracy=MAX_GNSS_ACCURACY,
        max_time_gap=5.0,
        max_distance_gap=30.0,
    ).build(data["Fix"])

    segment = trajectory.get_segment(SEGMENT_ID)

    mask = (
        (segment.distance >= START_S)
        & (segment.distance <= END_S)
    )

    points = segment.coordinates[mask]
    chainages = segment.distance[mask]
    speeds = segment.speed[mask]

    if len(points) < 3:
        raise ValueError(
            "Insufficient GNSS observations."
        )

    return points, chainages, speeds

def plot_initial_track_section(
    points: NDArray[np.float64],
    chainages: NDArray[np.float64],
    speeds: NDArray[np.float64],
    imu_profile,
):
    """
    Plot GNSS geometry, speed and IMU curvature
    for the initial railway section.
    """

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(14, 14),
    )

    # --------------------------------------------------
    # 1. GNSS geometry
    # --------------------------------------------------

    ax = axes[0]

    ax.plot(
        points[:, 0],
        points[:, 1],
        "o-",
        markersize=4,
        linewidth=1,
        label="GNSS trajectory",
    )

    # Annotate GNSS chainages
    for i, (point, s) in enumerate(
        zip(points, chainages)
    ):

        ax.annotate(
            f"{s:.0f}",
            xy=point,
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )

    ax.scatter(
        points[0, 0],
        points[0, 1],
        color="green",
        s=80,
        marker="o",
        label="Start",
        zorder=5,
    )

    ax.scatter(
        points[-1, 0],
        points[-1, 1],
        color="red",
        s=80,
        marker="x",
        label="End",
        zorder=5,
    )

    ax.set_aspect("equal")
    ax.set_xlabel("EOV Easting [m]")
    ax.set_ylabel("EOV Northing [m]")
    ax.set_title("Initial GNSS trajectory")
    ax.legend()
    ax.grid(True)

    # --------------------------------------------------
    # 2. GNSS speed
    # --------------------------------------------------

    ax = axes[1]

    ax.plot(
        chainages,
        speeds,
        "o-",
        markersize=4,
        linewidth=1,
        label="GNSS speed",
    )

    ax.axhline(
        1.0,
        color="red",
        linestyle="--",
        linewidth=1,
        label="Minimum IMU curvature speed",
    )

    ax.set_xlim(START_S, END_S)
    ax.set_xlabel("GNSS chainage [m]")
    ax.set_ylabel("Speed [m/s]")
    ax.set_title("GNSS speed profile")
    ax.legend()
    ax.grid(True)

    # --------------------------------------------------
    # 3. IMU curvature
    # --------------------------------------------------

    ax = axes[2]

    ax.plot(
        imu_profile.distance,
        imu_profile.curvature,
        ".-",
        markersize=3,
        linewidth=0.8,
        color="gray",
        label="IMU curvature",
    )

    ax.axhline(
        0.0,
        color="black",
        linewidth=0.7,
    )

    ax.set_xlim(START_S, END_S)
    ax.set_xlabel("GNSS chainage [m]")
    ax.set_ylabel("Curvature [1/m]")
    ax.set_title("IMU-derived curvature")
    ax.legend()
    ax.grid(True)

    # --------------------------------------------------
    # Save figure
    # --------------------------------------------------

    fig.tight_layout()

    output = (
        OUTPUT_DIR
        / "initial_track_section.png"
    )

    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"\nInitial track diagnostic saved: {output}"
    )

def estimate_initial_state(points, chainages):
    """
    Estimate initial position and heading
    from the first GNSS observations.
    """

    direction = points[2] - points[0]

    heading = np.arctan2(
        direction[1],
        direction[0],
    )

    tangent = np.array([
        np.cos(heading),
        np.sin(heading),
    ])

    start = (
        points[0]
        - (chainages[0] - START_S) * tangent
    )

    return start, float(heading)


def create_initial_alignment(
    model,
    start,
    heading,
):
    """
    Construct initial G1-continuous alignment.
    """

    length = END_S - START_S
    k = INITIAL_CURVATURE

    if model == "ARC":

        elements = [
            AlignmentElement(
                length=length,
                curvature=k,
            ),
        ]

    elif model == "CC":

        elements = [
            AlignmentElement(
                length=length / 2,
                curvature=0.0,
                end_curvature=k,
            ),
            AlignmentElement(
                length=length / 2,
                curvature=k,
                end_curvature=0.0,
            ),
        ]

    elif model == "CAC":

        transition_length = 25.0

        arc_length = (
            length - 2 * transition_length
        )

        elements = [
            AlignmentElement(
                length=transition_length,
                curvature=0.0,
                end_curvature=k,
            ),
            AlignmentElement(
                length=arc_length,
                curvature=k,
            ),
            AlignmentElement(
                length=transition_length,
                curvature=k,
                end_curvature=0.0,
            ),
        ]

    elif model == "LAL":

        elements = [
            AlignmentElement(105.5, 0.0),
            AlignmentElement(37.0, k),
            AlignmentElement(27.5, 0.0),
        ]

    elif model == "LCCL":

        elements = [
            AlignmentElement(105.5, 0.0),
            AlignmentElement(
                18.5,
                0.0,
                end_curvature=k,
            ),
            AlignmentElement(
                18.5,
                k,
                end_curvature=0.0,
            ),
            AlignmentElement(27.5, 0.0),
        ]

    elif model == "LCACL":

        elements = [
            AlignmentElement(103.5, 0.0),
            AlignmentElement(
                12.0,
                0.0,
                end_curvature=k,
            ),
            AlignmentElement(15.0, k),
            AlignmentElement(
                12.0,
                k,
                end_curvature=0.0,
            ),
            AlignmentElement(27.5, 0.0),
        ]

    else:
        raise ValueError(
            f"Unknown model: {model}"
        )

    return TrackAlignment(
        start_e=float(start[0]),
        start_n=float(start[1]),
        start_heading=heading,
        elements=elements,
    )


def evaluate_model(
    model: str,
    points: NDArray[np.float64],
    start: NDArray[np.float64],
    heading: float,
) -> dict:
    """
    Fit and evaluate a local alignment model.

    Supported models:
        ARC: single circular arc
        CC:  G2-continuous clothoid-clothoid
        CAC: G2-continuous clothoid-arc-clothoid
    """

    initial = create_initial_alignment(
        model,
        start,
        heading,
    )

    # --------------------------------------------------
    # 1. Fit model
    # --------------------------------------------------

    if model == "ARC":

        result = fit_alignment(
            points=points,
            initial_alignment=initial,
            min_element_length=10.0,
            max_curvature=0.05,
            f_scale=0.05,
            max_nfev=1000,
            start_position_sigma=1.0,
            min_length_factor=1.0,
            max_length_factor=1.0,
        )

        parameter_count = 5


    elif model in (
            "CC",
            "CAC",
            "LAL",
            "LCCL",
            "LCACL",
    ):

        result = fit_alignment_g2(
            points=points,
            initial_alignment=initial,
            mode=model,
            min_element_length=10.0,
            max_curvature=0.05,
            f_scale=0.05,
            max_nfev=1000,
            start_position_sigma=1.0,
        )

        parameter_count = {
            "CC": 5,
            "CAC": 6,
            "LAL": 6,
            "LCCL": 7,
            "LCACL": 8,
        }[model]

    else:

        raise ValueError(
            f"Unsupported model: {model}"
        )

    # --------------------------------------------------
    # 2. Evaluate orthogonal GNSS residuals
    # --------------------------------------------------

    alignment = result.alignment

    projection = alignment.project_points(points)

    distances = projection.distances

    rms = float(
        np.sqrt(np.mean(distances**2))
    )

    maximum = float(
        np.max(distances)
    )

    # --------------------------------------------------
    # 3. Calculate diagnostic BIC
    # --------------------------------------------------

    n = len(points)

    rss = float(
        np.sum(distances**2)
    )

    bic = float(
        n * np.log(
            max(rss / n, 1e-20)
        )
        + parameter_count * np.log(n)
    )

    # --------------------------------------------------
    # 4. Return model results
    # --------------------------------------------------
    endpoint_mask = (
        (projection.chainages <= 1e-6)
        | (
            projection.chainages
            >= alignment.length - 1e-6
        )
    )

    interior_mask = ~endpoint_mask

    interior_distances = (
        projection.distances[interior_mask]
    )

    interior_rms = float(
        np.sqrt(
            np.mean(interior_distances**2)
        )
    )

    lateral_rms = float(
        np.sqrt(
            np.mean(projection.residuals**2)
        )
    )

    return {
        "model": model,
        "alignment": alignment,
        "result": result,
        "rms": rms,
        "maximum": maximum,
        "bic": bic,
        "parameters": parameter_count,
        "projection": projection,
        "interior_rms": interior_rms,
        "lateral_rms": lateral_rms,
        "endpoint_count": int(np.sum(endpoint_mask)),
    }

def print_results(results):

    print("\nLocal alignment model comparison")
    print("--------------------------------")

    print(
        f"{'Model':8s}"
        f"{'Elements':>10s}"
        f"{'Parameters':>12s}"
        f"{'Total RMS [cm]':>12s}"
        f"{'Interior RMS [cm]':>12s}"
        f"{'Lateral RMS [cm]':>12s}"
        f"{'Max [cm]':>12s}"
        f"{'BIC':>12s}"
        f"{'Success':>10s}"
        f"{'Endpoint count':>12s}"
    )

    for item in results:

        alignment = item["alignment"]

        print(
            f"{item['model']:8s}"
            f"{alignment.element_count:10d}"
            f"{item['parameters']:12d}"
            f"{item['rms'] * 100:12.3f}"
            f"{item['interior_rms'] * 100:12.3f}"
            f"{item['lateral_rms'] * 100:12.3f}"
            f"{item['maximum'] * 100:12.3f}"
            f"{item['bic']:12.2f}"
            f"{str(item['result'].success):>10s}"
            f"{item['endpoint_count']:12d}"
        )

        for element in alignment.elements:

            print(
                f"    {element.element_type:10s}"
                f" L={element.length:8.3f}"
                f" k0={element.kappa_start:+.7f}"
                f" k1={element.kappa_end:+.7f}"
            )

        projection = item["projection"]
        alignment = item["alignment"]

        endpoint_mask = (
                (projection.chainages <= 1e-6)
                | (projection.chainages >= alignment.length - 1e-6)
        )

        print(
            f"    Endpoint projections: "
            f"{np.sum(endpoint_mask)}"
        )

        if np.any(endpoint_mask):
            print(
                f"    Maximum endpoint distance: "
                f"{np.max(projection.distances[endpoint_mask]):.3f} m"
            )

        index = int(
            np.argmax(projection.distances)
        )

        print(
            f"    Worst point: {index}, "
            f"chainage={projection.chainages[index]:.3f} m, "
            f"distance={projection.distances[index]:.3f} m"
        )


def plot_results(points, results):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 6),
    )

    axes[0].plot(
        points[:, 0],
        points[:, 1],
        "ko",
        markersize=4,
        label="GNSS",
    )

    for item in results:

        alignment = item["alignment"]

        ss = np.linspace(
            0.0,
            alignment.length,
            500,
        )

        xy = np.array([
            alignment.position(float(s))
            for s in ss
        ])

        axes[0].plot(
            xy[:, 0],
            xy[:, 1],
            label=item["model"],
        )

        axes[1].plot(
            item["projection"].chainages,
            item["projection"].residuals * 100,
            "o-",
            markersize=3,
            label=item["model"],
        )

    axes[0].set_aspect("equal")
    axes[0].set_title("Local alignment models")
    axes[0].set_xlabel("EOV Easting [m]")
    axes[0].set_ylabel("EOV Northing [m]")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].axhline(
        0.0,
        color="black",
        linewidth=0.5,
    )

    axes[1].set_title("GNSS residuals")
    axes[1].set_xlabel("Fitted chainage [m]")
    axes[1].set_ylabel("Residual [cm]")
    axes[1].legend()
    axes[1].grid(True)

    fig.tight_layout()

    output = (
        OUTPUT_DIR
        / "local_clothoid_model_comparison.png"
    )

    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"\nFigure saved: {output}")

def analyze_chainage_difference(
    chainages,
    results,
):
    """
    Compare original GNSS chainages with fitted
    alignment chainages.

    Fit an affine chainage transformation:

        s_alignment = a + b * s_gnss_local

    Endpoint projections are excluded.
    """

    original_local_s = np.asarray(
        chainages - START_S,
        dtype=np.float64,
    )

    print("\nChainage consistency")
    print("--------------------")

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 9),
        sharex=True,
    )

    for item in results:

        projection = item["projection"]
        alignment = item["alignment"]

        fitted_s = projection.chainages

        difference = (
            fitted_s - original_local_s
        )

        endpoint_mask = (
            (fitted_s <= 1e-6)
            | (
                fitted_s
                >= alignment.length - 1e-6
            )
        )

        valid = (
            np.isfinite(original_local_s)
            & np.isfinite(fitted_s)
            & ~endpoint_mask
        )

        if np.sum(valid) < 3:
            continue

        x = original_local_s[valid]
        y = fitted_s[valid]

        # Affine transformation
        b, a = np.polyfit(
            x,
            y,
            deg=1,
        )

        predicted = a + b * x

        residuals = y - predicted

        median_offset = float(
            np.median(difference[valid])
        )

        std_difference = float(
            np.std(difference[valid])
        )

        affine_rms = float(
            np.sqrt(
                np.mean(residuals**2)
            )
        )

        print(
            f"\n{item['model']}"
            f"\n  Median offset: {median_offset:+.3f} m"
            f"\n  Offset std:    {std_difference:.3f} m"
            f"\n  Affine a:      {a:+.3f} m"
            f"\n  Affine b:      {b:.8f}"
            f"\n  Affine RMS:    {affine_rms:.3f} m"
        )

        # Original chainage differences
        axes[0].plot(
            original_local_s[valid] + START_S,
            difference[valid],
            "o-",
            markersize=4,
            label=item["model"],
        )

        # Residuals after affine correction
        axes[1].plot(
            x + START_S,
            residuals,
            "o-",
            markersize=4,
            label=item["model"],
        )

    axes[0].axhline(
        0.0,
        color="black",
        linewidth=0.7,
    )

    axes[0].set_ylabel(
        "Alignment - GNSS chainage [m]"
    )

    axes[0].set_title(
        "Chainage differences"
    )

    axes[0].grid(True)
    axes[0].legend()

    axes[1].axhline(
        0.0,
        color="black",
        linewidth=0.7,
    )

    axes[1].set_xlabel(
        "Original GNSS chainage [m]"
    )

    axes[1].set_ylabel(
        "Affine residual [m]"
    )

    axes[1].set_title(
        "Residuals after affine chainage correction"
    )

    axes[1].grid(True)
    axes[1].legend()

    fig.tight_layout()

    output = (
        OUTPUT_DIR
        / "local_chainage_consistency.png"
    )

    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"\nChainage diagnostic saved: {output}"
    )

def export_initial_gnss_dxf(
    points: NDArray[np.float64],
    chainages: NDArray[np.float64],
):
    """
    Export initial GNSS trajectory for QGIS inspection.

    Coordinates are in EOV (EPSG:10660).
    """

    import ezdxf

    output = (
        OUTPUT_DIR
        / "initial_gnss_0_100m.dxf"
    )

    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 6

    msp = doc.modelspace()

    doc.layers.new(
        "GNSS_POINTS",
        dxfattribs={"color": 1},
    )

    doc.layers.new(
        "GNSS_TRAJECTORY",
        dxfattribs={"color": 3},
    )

    doc.layers.new(
        "CHAINAGE_LABELS",
        dxfattribs={"color": 5},
    )

    for point, s in zip(points, chainages):

        e, n = point

        msp.add_point(
            (float(e), float(n)),
            dxfattribs={
                "layer": "GNSS_POINTS",
            },
        )

        msp.add_text(
            f"{s:.1f}",
            dxfattribs={
                "layer": "CHAINAGE_LABELS",
                "height": 0.8,
                "insert": (
                    float(e) + 0.0,
                    float(n) + 0.0,
                ),
            },
        )

    msp.add_lwpolyline(
        points,
        dxfattribs={
            "layer": "GNSS_TRAJECTORY",
        },
    )

    doc.saveas(output)

    print(
        f"GNSS DXF saved: {output}"
    )

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    points, chainages, speeds = load_local_points()

    print(
        f"GNSS observations: {len(points)}"
    )

    print(
        f"Chainage range: "
        f"{chainages[0]:.2f} - "
        f"{chainages[-1]:.2f} m"
    )

    print(
        f"Speed range: "
        f"{np.nanmin(speeds):.3f} - "
        f"{np.nanmax(speeds):.3f} m/s"
    )

    imu_profile = load_local_imu_profile()

    plot_initial_track_section(
        points=points,
        chainages=chainages,
        speeds=speeds,
        imu_profile=imu_profile,
    )

    export_initial_gnss_dxf(
        points=points,
        chainages=chainages,
    )

def main_old():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    points, chainages = load_local_points()

    print(
        f"Local GNSS observations: {len(points)}"
    )

    start, heading = estimate_initial_state(
        points,
        chainages,
    )

    for model in MODELS:
        initial = create_initial_alignment(
            model,
            start,
            heading,
        )

        print(
            model,
            "length:",
            initial.length,
            "elements:",
            initial.element_count,
        )

    results = []

    for model in MODELS:

        print(f"\nFitting model: {model}")

        item = evaluate_model(
            model,
            points,
            start,
            heading,
        )

        results.append(item)

        output = (
            OUTPUT_DIR
            / f"local_clothoid_{model.lower()}.dxf"
        )

        write_alignment_dxf(
            file_path=output,
            points=points,
            alignment=item["alignment"],
            sampling_step=0.5,
        )

    print_results(results)

    plot_results(points, results)

    imu_profile = load_local_imu_profile()

    plot_imu_model_curvature(
        imu_profile=imu_profile,
        results=results,
    )

    analyze_chainage_difference(
        chainages,
        results,
    )

    """
    test_cac_minimum_length_sensitivity(
        points,
        start,
        heading,
    )
    """
    print("\nGNSS point spacing")
    print("------------------")

    for i in range(1, len(points)):
        ds = chainages[i] - chainages[i - 1]

        dp = np.linalg.norm(
            points[i] - points[i - 1]
        )

        print(
            f"{i:3d} "
            f"s={chainages[i]:9.3f} "
            f"ds={ds:8.3f} "
            f"dp={dp:8.3f}"
        )

    print("\nInitial and fitted alignment starts")
    print("-----------------------------------")

    print(
        f"Initial start: "
        f"E={start[0]:.3f}, N={start[1]:.3f}"
    )

    for item in results:
        alignment = item["alignment"]

        print(
            f"{item['model']:6s} "
            f"E={alignment.start_e:.3f}, "
            f"N={alignment.start_n:.3f}, "
            f"heading={np.degrees(alignment.start_heading):.4f} deg"
        )

if __name__ == "__main__":
    main()