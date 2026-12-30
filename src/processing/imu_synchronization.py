import numpy as np
import pandas as pd


def synchronize_gyro_gnss(
    gyro: pd.DataFrame,
    fixes: pd.DataFrame,
    max_accuracy: float | None = None,
    mock_only: bool = True,
) -> pd.DataFrame:
    """
    Synchronize gyroscope observations with GNSS speed.

    GNSS speed is linearly interpolated to gyroscope timestamps
    using Android elapsedRealtimeNanos.

    Returns
    -------
    pandas.DataFrame
        Gyroscope observations with interpolated GNSS speed.
    """

    gyro = gyro.copy()
    fixes = fixes.copy()

    if mock_only:

        if "MockLocation" not in fixes.columns:
            raise ValueError(
                "MockLocation column is required when mock_only=True."
            )

        fixes["MockLocation"] = pd.to_numeric(
            fixes["MockLocation"],
            errors="coerce",
        )

        fixes = fixes[
            fixes["MockLocation"] == 1
            ].copy()

    if max_accuracy is not None:

        if "AccuracyMeters" not in fixes.columns:
            raise ValueError(
                "AccuracyMeters column is required."
            )

        fixes["AccuracyMeters"] = pd.to_numeric(
            fixes["AccuracyMeters"],
            errors="coerce",
        )

        fixes = fixes[
            fixes["AccuracyMeters"] <= max_accuracy
            ].copy()

    # Convert numeric fields
    gyro_columns = [
        "elapsedRealtimeNanos",
        "UncalGyroXRadPerSec",
        "UncalGyroYRadPerSec",
        "UncalGyroZRadPerSec",
        "DriftXRadPerSec",
        "DriftYRadPerSec",
        "DriftZRadPerSec",
    ]

    for column in gyro_columns:
        gyro[column] = pd.to_numeric(
            gyro[column],
            errors="coerce",
        )

    fixes["elapsedRealtimeNanos"] = pd.to_numeric(
        fixes["elapsedRealtimeNanos"],
        errors="coerce",
    )

    fixes["SpeedMps"] = pd.to_numeric(
        fixes["SpeedMps"],
        errors="coerce",
    )

    # Remove invalid observations
    gyro = gyro.dropna(
        subset=gyro_columns
    )

    fixes = fixes.dropna(
        subset=[
            "elapsedRealtimeNanos",
            "SpeedMps",
        ]
    )

    # Sort by monotonic timestamp
    gyro = gyro.sort_values(
        "elapsedRealtimeNanos"
    )

    fixes = fixes.sort_values(
        "elapsedRealtimeNanos"
    )

    # Remove duplicate GNSS timestamps
    fixes = fixes.drop_duplicates(
        subset="elapsedRealtimeNanos",
        keep="first",
    )

    if len(fixes) < 2:
        raise ValueError(
            "At least two GNSS speed observations are required."
        )

    # Use relative time to avoid precision loss
    t0 = fixes["elapsedRealtimeNanos"].iloc[0]

    t_gyro = (
        gyro["elapsedRealtimeNanos"].to_numpy()
        - t0
    ) * 1e-9

    t_gnss = (
        fixes["elapsedRealtimeNanos"].to_numpy()
        - t0
    ) * 1e-9

    speed = fixes["SpeedMps"].to_numpy(
        dtype=np.float64
    )

    # Interpolate GNSS speed
    interpolated_speed = np.interp(
        t_gyro,
        t_gnss,
        speed,
        left=np.nan,
        right=np.nan,
    )

    gyro["SpeedMps"] = interpolated_speed

    # Correct gyroscope bias
    for axis in ("X", "Y", "Z"):

        gyro[f"Gyro{axis}RadPerSec"] = (
            gyro[f"UncalGyro{axis}RadPerSec"]
            - gyro[f"Drift{axis}RadPerSec"]
        )

    return gyro.dropna(
        subset=["SpeedMps"]
    ).reset_index(drop=True)