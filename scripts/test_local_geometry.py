"""Compare local line, arc and G1 line-arc-line models on GNSS observations.

Run from repository root:
    python scripts/test_local_geometry.py

The selected chainages refer to the ORIGINAL GNSS trajectory, not to the
optimized alignment. No IMU data are required for this diagnostic.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from src.io.gnss_logger_reader import GnssLoggerReader
from src.processing.trajectory_builder import TrajectoryBuilder
from src.models.alignment import TrackAlignment, AlignmentElement
from src.fitting.alignment_fit import fit_alignment

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "raw" / "gnss_log_2026_05_29_16_00_11.txt"
OUTPUT_DIR = PROJECT_ROOT / "data" / "results"
SEGMENT_ID = 0
START_S = 1025.0
END_S = 1150.0


def initial_state(points):
    """Estimate initial point and travel direction from the first observations."""
    direction = points[min(4, len(points) - 1)] - points[0]
    if np.linalg.norm(direction) < 1e-6:
        raise ValueError("Cannot estimate initial heading from GNSS points.")
    return float(points[0, 0]), float(points[0, 1]), float(np.arctan2(direction[1], direction[0]))


def make_alignment(start, lengths, curvatures):
    return TrackAlignment(
        start_e=start[0], start_n=start[1], start_heading=start[2],
        elements=[AlignmentElement(length=float(L), curvature=float(k))
                  for L, k in zip(lengths, curvatures)],
    )


def evaluate(name, alignment, points):
    projection = alignment.project_points(points)
    d = projection.distances
    return dict(name=name, alignment=alignment, projection=projection,
                rms=float(np.sqrt(np.mean(d**2))),
                median=float(np.median(d)), maximum=float(np.max(d)),
                p95=float(np.percentile(d, 95)))


def fit_candidate(points, start, lengths, curvatures):
    initial = make_alignment(start, lengths, curvatures)
    result = fit_alignment(
        points=points,
        initial_alignment=initial,
        min_element_length=5.0,
        max_curvature=0.03,
        f_scale=0.05,
        max_nfev=1500,
        start_position_sigma=0.10,
        min_length_factor=0.5,
        max_length_factor=1.5,
    )
    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = GnssLoggerReader(DATA_FILE).read()
    trajectory = TrajectoryBuilder(
        max_accuracy=0.20, max_time_gap=5.0, max_distance_gap=30.0
    ).build(data["Fix"])
    segment = trajectory.get_segment(SEGMENT_ID)
    mask = (segment.distance >= START_S) & (segment.distance <= END_S)
    points = np.asarray(segment.coordinates[mask], dtype=float)
    source_s = np.asarray(segment.distance[mask], dtype=float)
    if len(points) < 10:
        raise ValueError(f"Only {len(points)} GNSS points in selected interval.")
    if not np.all(np.diff(source_s) > 0):
        raise ValueError("Selected GNSS chainages are not strictly increasing.")

    start = initial_state(points)
    observed_length = float(source_s[-1] - source_s[0])
    # A little extra length prevents endpoint clipping from dominating the fit.
    base_length = observed_length + 10.0
    print(f"GNSS section: {START_S:.1f}-{END_S:.1f} m; {len(points)} points")
    print(f"Observed chainage span: {observed_length:.2f} m")

    candidates = []
    for name, lengths, curvatures in [
        ("A: line", [base_length], [0.0]),
        ("B: right arc", [base_length], [-0.001]),
        ("B: left arc", [base_length], [0.001]),
    ]:
        try:
            result = fit_candidate(points, start, lengths, curvatures)
            if result.success and np.isfinite(result.final_rms):
                candidates.append(evaluate(name, result.alignment, points))
        except (ValueError, RuntimeError) as exc:
            print(f"Candidate {name} failed: {exc}")

    # Multi-start G1 line-arc-line. Initial arc position and curvature vary.
    for fraction in (0.25, 0.45, 0.65):
        for arc_fraction in (0.2, 0.4):
            for k in (-0.005, -0.002, -0.0007, 0.0007, 0.002, 0.005):
                L_arc = base_length * arc_fraction
                L_before = base_length * fraction
                L_after = base_length - L_before - L_arc
                if L_after < 10.0:
                    continue
                name = f"C: line-arc-line ({fraction:.2f}, {arc_fraction:.2f}, {k:+.4f})"
                try:
                    result = fit_candidate(
                        points, start, [L_before, L_arc, L_after], [0.0, k, 0.0]
                    )
                    if result.success and np.isfinite(result.final_rms):
                        candidates.append(evaluate(name, result.alignment, points))
                except (ValueError, RuntimeError) as exc:
                    print(f"Candidate {name} failed: {exc}")

    if not candidates:
        raise RuntimeError("No successful local fit.")

    best = {}
    for item in candidates:
        group = item["name"][0]
        if group not in best or item["rms"] < best[group]["rms"]:
            best[group] = item

    print("\nBest models (unpenalized geometric RMS):")
    for group in ("A", "B", "C"):
        if group not in best:
            print(f"{group}: no successful fit")
            continue
        item = best[group]
        a = item["alignment"]
        print(f"\n{item['name']}")
        print(f"  RMS={item['rms']*100:.2f} cm; median={item['median']*100:.2f} cm; "
              f"P95={item['p95']*100:.2f} cm; max={item['maximum']*100:.2f} cm")
        print(f"  Alignment length={a.length:.2f} m")
        for j, el in enumerate(a.elements):
            radius = np.inf if el.curvature == 0 else 1.0 / abs(el.curvature)
            print(f"  Element {j}: L={el.length:.2f} m, "
                  f"k={el.curvature:+.7f} 1/m, R={radius:.1f} m")
        if group == "C":
            print("  Arc boundaries in local fitted chainage: "
                  f"{a.chainages[1]:.2f}, {a.chainages[2]:.2f} m")
            print("  NOTE: these are not original GNSS chainages.")

    fig, axes = plt.subplots(2, 1, figsize=(11, 9))
    axes[0].plot(points[:, 0], points[:, 1], "k.", label="GNSS", markersize=5)
    colors = {"A": "tab:blue", "B": "tab:orange", "C": "tab:green"}
    for group in ("A", "B", "C"):
        if group not in best:
            continue
        item = best[group]
        a = item["alignment"]
        ss = np.linspace(0.0, a.length, 600)
        xy = np.array([a.position(float(s)) for s in ss])
        axes[0].plot(xy[:, 0], xy[:, 1], color=colors[group],
                     label=f"{group}: RMS {item['rms']*100:.1f} cm")
        axes[1].plot(source_s, item["projection"].distances * 100,
                     ".-", markersize=3, color=colors[group], label=group)
    axes[0].set_aspect("equal", adjustable="datalim")
    axes[0].set_xlabel("EOV Easting [m]")
    axes[0].set_ylabel("EOV Northing [m]")
    axes[0].set_title("Local GNSS geometry: model comparison")
    axes[0].legend()
    axes[0].grid(True)
    axes[1].set_xlabel("Original GNSS chainage [m]")
    axes[1].set_ylabel("Orthogonal distance [cm]")
    axes[1].set_title("Point-to-model distances (same GNSS points)")
    axes[1].legend()
    axes[1].grid(True)
    fig.tight_layout()
    out = OUTPUT_DIR / f"local_geometry_{SEGMENT_ID}_{int(START_S)}_{int(END_S)}.png"
    fig.savefig(out, dpi=250, bbox_inches="tight")
    print(f"\nFigure saved to: {out}")
    plt.show()


if __name__ == "__main__":
    main()
