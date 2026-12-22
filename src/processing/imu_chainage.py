import numpy as np
import pandas as pd

from pyproj import Transformer

from src.models.trajectory import Trajectory


def assign_imu_chainage(
    imu: pd.DataFrame,
    fixes: pd.DataFrame,
    trajectory: Trajectory,
    segment_id: int = 0,
    max_accuracy: float = 0.20,
    max_time_gap: float = 5.0,
) -> pd.DataFrame:
    """
    Assign GNSS trajectory chainage to IMU observations.

    GNSS fixes are matched to trajectory observations using
    UTC timestamps and projected coordinates.

    Chainage is interpolated using Android monotonic timestamps.

    Interpolation is restricted to the selected trajectory
    segment and does not cross large GNSS time gaps.

    Parameters
    ----------
    imu : pandas.DataFrame
        Synchronized IMU observations.
    fixes : pandas.DataFrame
        Original GNSS Logger Fix records.
    trajectory : Trajectory
        Projected and filtered GNSS trajectory.
    segment_id : int
        Trajectory segment to use.
    max_accuracy : float
        Maximum GNSS horizontal accuracy [m].
    max_time_gap : float
        Maximum allowed interpolation interval [s].

    Returns
    -------
    pandas.DataFrame
        IMU observations with ChainageMeters.
        Invalid chainages are represented by NaN.
    """

    result = imu.copy()

    result["ChainageMeters"] = np.nan

    # Select trajectory segment
    segment = trajectory.get_segment(segment_id)

    trajectory_time = pd.to_datetime(
        segment.timestamp,
        utc=True,
    )

    trajectory_s = np.asarray(
        segment.distance,
        dtype=np.float64,
    )

    trajectory_coordinates = np.asarray(
        segment.coordinates,
        dtype=np.float64,
    )

    # Filter original GNSS fixes
    gnss = fixes.copy()

    gnss = gnss[
        (pd.to_numeric(
            gnss["MockLocation"],
            errors="coerce",
        ) == 1)
        &
        (pd.to_numeric(
            gnss["AccuracyMeters"],
            errors="coerce",
        ) <= max_accuracy)
    ].copy()

    gnss["provider_priority"] = (
        gnss["Provider"]
        .map({"GPS": 0, "FLP": 1})
        .fillna(2)
    )

    gnss = gnss.sort_values(
        ["UnixTimeMillis", "provider_priority"]
    )

    gnss = gnss.drop_duplicates(
        subset=[
            "UnixTimeMillis",
            "LatitudeDegrees",
            "LongitudeDegrees",
        ],
        keep="first",
    )

    # Transform original fixes to EOV
    transformer = Transformer.from_crs(
        "EPSG:4937",
        "EPSG:10660",
        always_xy=True,
        allow_ballpark=False,
        only_best=True,
    )

    e, n, _ = transformer.transform(
        gnss["LongitudeDegrees"].to_numpy(dtype=float),
        gnss["LatitudeDegrees"].to_numpy(dtype=float),
        gnss["AltitudeMeters"].to_numpy(dtype=float),
    )

    gnss["E"] = e
    gnss["N"] = n

    gnss["Timestamp"] = pd.to_datetime(
        gnss["UnixTimeMillis"],
        unit="ms",
        utc=True,
    )

    gnss["elapsedRealtimeNanos"] = pd.to_numeric(
        gnss["elapsedRealtimeNanos"],
        errors="coerce",
    )

    # Match trajectory observations to original fixes
    matched_times = []
    matched_chainages = []

    for timestamp, coordinate, chainage in zip(
        trajectory_time,
        trajectory_coordinates,
        trajectory_s,
    ):

        candidates = gnss[
            gnss["Timestamp"] == timestamp
        ]

        if candidates.empty:
            continue

        distances = np.hypot(
            candidates["E"].to_numpy() - coordinate[0],
            candidates["N"].to_numpy() - coordinate[1],
        )

        nearest = int(np.argmin(distances))

        if distances[nearest] > 0.02:
            continue

        record = candidates.iloc[nearest]

        elapsed = record["elapsedRealtimeNanos"]

        if not np.isfinite(elapsed):
            continue

        matched_times.append(elapsed)
        matched_chainages.append(chainage)

    if len(matched_times) < 2:
        raise ValueError(
            "Insufficient matched GNSS observations."
        )

    # Sort matched GNSS observations by monotonic time
    matched_times = np.asarray(
        matched_times,
        dtype=np.int64,
    )

    matched_chainages = np.asarray(
        matched_chainages,
        dtype=np.float64,
    )

    order = np.argsort(matched_times)

    matched_times = matched_times[order]
    matched_chainages = matched_chainages[order]

    # Remove duplicate timestamps
    unique_times, indices = np.unique(
        matched_times,
        return_index=True,
    )

    matched_times = unique_times
    matched_chainages = matched_chainages[indices]

    # Convert IMU timestamps
    imu_times = pd.to_numeric(
        result["elapsedRealtimeNanos"],
        errors="coerce",
    ).to_numpy(dtype=np.float64)

    # Interpolate only between nearby GNSS fixes
    for i in range(len(matched_times) - 1):

        t0 = matched_times[i]
        t1 = matched_times[i + 1]

        dt = (t1 - t0) * 1e-9

        if dt <= 0 or dt > max_time_gap:
            continue

        mask = (
            (imu_times >= t0)
            & (imu_times <= t1)
        )

        if not np.any(mask):
            continue

        fraction = (
            (imu_times[mask] - t0)
            / (t1 - t0)
        )

        result.loc[
            mask,
            "ChainageMeters",
        ] = (
            matched_chainages[i]
            + fraction
            * (
                matched_chainages[i + 1]
                - matched_chainages[i]
            )
        )

    return result