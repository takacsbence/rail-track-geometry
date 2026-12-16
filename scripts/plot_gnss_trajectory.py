from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from pyproj import Transformer
from pyproj import CRS
from pyproj.transformer import TransformerGroup

from src.io.gnss_logger_reader import (
    GnssLoggerReader,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "data" / "raw" / "gnss_log_2026_05_29_16_00_11.txt"


def main():

    # Load GNSS Logger data
    reader = GnssLoggerReader(DATA_FILE)
    data = reader.read()

    fixes = data["Fix"].copy()

    print(f"Total GNSS fixes: {len(fixes)}")

    # Select external GNSS positions
    fixes = fixes[
        (fixes["MockLocation"] == 1)
        & (fixes["AccuracyMeters"] <= 0.05)
    ].copy()

    print(f"Selected GNSS fixes: {len(fixes)}")

    # Sort by timestamp
    fixes = fixes.sort_values("UnixTimeMillis")

    # Remove duplicate positions at identical timestamps
    fixes = fixes.drop_duplicates(
        subset=[
            "UnixTimeMillis",
            "LatitudeDegrees",
            "LongitudeDegrees",
        ]
    )

    print(f"Unique GNSS fixes: {len(fixes)}")

    # Convert WGS84 coordinates to Hungarian EOV
    transformer = Transformer.from_crs(
        "EPSG:4937",
        "EPSG:10660",
        always_xy=True,
        allow_ballpark=False,
        only_best=True,
    )

    e, n, h = transformer.transform(
        fixes["LongitudeDegrees"].to_numpy(),
        fixes["LatitudeDegrees"].to_numpy(),
        fixes["AltitudeMeters"].to_numpy(),
    )

    fixes["E"] = e
    fixes["N"] = n
    fixes["H"] = h

    group = TransformerGroup(
        CRS.from_epsg(4937),
        CRS.from_epsg(10660),
        always_xy=True,
    )

    print("Best available:", group.best_available)

    for transformer in group.transformers:
        print()
        print("Description:", transformer.description)
        print("Accuracy:", transformer.accuracy)


    # Calculate distances between consecutive points
    de = np.diff(e)
    dn = np.diff(n)

    distances = np.hypot(de, dn)

    cumulative_distance = np.concatenate(
        ([0.0], np.cumsum(distances))
    )

    fixes["distance"] = cumulative_distance

    print()
    print("Trajectory statistics")
    print("---------------------")

    print(f"Total trajectory length: {cumulative_distance[-1]:.2f} m")
    print(f"Mean point spacing: {np.mean(distances):.3f} m")
    print(f"Median point spacing: {np.median(distances):.3f} m")
    print(f"Maximum point spacing: {np.max(distances):.3f} m")

    # Calculate time intervals
    timestamps = fixes["UnixTimeMillis"].to_numpy()

    dt = np.diff(timestamps) / 1000.0

    # Calculate velocities from consecutive positions
    velocity = np.full_like(distances, np.nan)

    valid = dt > 0

    velocity[valid] = distances[valid] / dt[valid]

    print()
    print("Time interval statistics")
    print("------------------------")

    print(f"Median dt: {np.median(dt):.2f} s")
    print(f"Maximum dt: {np.max(dt):.2f} s")

    print()
    print("Large position gaps")
    print("-------------------")

    gap_indices = np.where(distances > 30.0)[0]

    for i in gap_indices:
        print(
            f"Index {i:5d}: "
            f"distance={distances[i]:8.2f} m, "
            f"dt={dt[i]:6.2f} s, "
            f"velocity={velocity[i]:6.2f} m/s"
        )

    print()
    print("Velocity statistics")
    print("-------------------")

    print(
        f"Median velocity: "
        f"{np.nanmedian(velocity):.2f} m/s"
    )

    print(
        f"Maximum velocity: "
        f"{np.nanmax(velocity):.2f} m/s"
    )

    # Plot trajectory
    fig, ax = plt.subplots(figsize=(10, 10))

    ax.plot(
        e,
        n,
        ".-",
        markersize=2,
        linewidth=0.5,
    )

    ax.set_aspect("equal")

    ax.set_xlabel("EOV Easting [m]")
    ax.set_ylabel("EOV Northing [m]")

    ax.set_title("GNSS railway trajectory")

    ax.grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()