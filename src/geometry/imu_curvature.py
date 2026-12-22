import numpy as np
import pandas as pd

from scipy.ndimage import gaussian_filter1d

from src.geometry.curvature import CurvatureProfile

def estimate_curvature_imu(
    synchronized: pd.DataFrame,
    min_speed: float = 1.0,
    smoothing_seconds: float = 0.5,
    gyro_axis: str = "Z",
    gyro_sign: float = 1.0,
) -> pd.DataFrame:
    """
    Estimate horizontal track curvature from synchronized
    gyroscope measurements and GNSS speed.

    This preliminary implementation assumes that the selected
    gyroscope axis approximately represents the vehicle yaw axis.

    Parameters
    ----------
    synchronized : pandas.DataFrame
        Output of synchronize_gyro_gnss().
    min_speed : float
        Minimum speed for curvature estimation [m/s].
    smoothing_seconds : float
        Gaussian smoothing standard deviation [s].
    gyro_axis : str
        Gyroscope axis: X, Y or Z.
    gyro_sign : float
        Sign convention correction, either +1 or -1.

    Returns
    -------
    pandas.DataFrame
        Time-ordered observations containing corrected yaw rate,
        interpolated speed and estimated curvature [1/m].
        Curvature is NaN when speed is below min_speed.
    """

    axis = gyro_axis.upper()

    if axis not in ("X", "Y", "Z"):
        raise ValueError(
            "gyro_axis must be X, Y or Z."
        )

    if gyro_sign not in (-1.0, 1.0):
        raise ValueError(
            "gyro_sign must be +1.0 or -1.0."
        )

    if min_speed <= 0:
        raise ValueError(
            "min_speed must be positive."
        )

    if smoothing_seconds < 0:
        raise ValueError(
            "smoothing_seconds cannot be negative."
        )

    required_columns = [
        "elapsedRealtimeNanos",
        "SpeedMps",
        f"Gyro{axis}RadPerSec",
    ]

    missing = [
        column
        for column in required_columns
        if column not in synchronized.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df = synchronized.copy()

    for column in required_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df = df.dropna(
        subset=required_columns
    )

    df = df.sort_values(
        "elapsedRealtimeNanos"
    )

    df = df.drop_duplicates(
        subset="elapsedRealtimeNanos",
        keep="first",
    ).reset_index(drop=True)

    if len(df) < 3:
        raise ValueError(
            "At least three valid IMU observations are required."
        )

    # Relative monotonic time [s].
    # Integer subtraction avoids precision loss at large timestamps.
    timestamps = df[
        "elapsedRealtimeNanos"
    ].to_numpy(dtype=np.int64)

    time = (
        timestamps - timestamps[0]
    ).astype(np.float64) * 1e-9

    dt = np.diff(time)

    valid_dt = dt[
        np.isfinite(dt) & (dt > 0)
    ]

    if len(valid_dt) == 0:
        raise ValueError(
            "Cannot determine IMU sampling interval."
        )

    median_dt = float(np.median(valid_dt))

    # Bias-corrected gyroscope data from synchronization.
    yaw_rate = (
        df[f"Gyro{axis}RadPerSec"]
        .to_numpy(dtype=np.float64)
        * gyro_sign
    )

    speed = df[
        "SpeedMps"
    ].to_numpy(dtype=np.float64)

    # Smooth yaw rate before dividing by speed.
    if smoothing_seconds > 0:

        sigma_samples = (
            smoothing_seconds / median_dt
        )

        yaw_rate_smoothed = gaussian_filter1d(
            yaw_rate,
            sigma=sigma_samples,
            mode="nearest",
        )

    else:
        yaw_rate_smoothed = yaw_rate.copy()

    # Curvature is unreliable at low speeds.
    curvature = np.full(
        len(df),
        np.nan,
        dtype=np.float64,
    )

    valid_speed = (
        np.isfinite(speed)
        & (speed >= min_speed)
    )

    curvature[valid_speed] = (
        yaw_rate_smoothed[valid_speed]
        / speed[valid_speed]
    )

    df["TimeSeconds"] = time

    df["YawRateRadPerSec"] = yaw_rate

    df["YawRateSmoothedRadPerSec"] = (
        yaw_rate_smoothed
    )

    df["CurvaturePerMeter"] = curvature

    return df

from scipy.ndimage import gaussian_filter1d


def resample_imu_curvature(
    imu: pd.DataFrame,
    start_s: float = 0.0,
    end_s: float = 1000.0,
    step: float = 1.0,
    smoothing_length: float = 5.0,
    min_samples: int = 3,
    max_gap: float = 10.0,
) -> pd.DataFrame:
    """
    Resample IMU-derived curvature onto a regular chainage grid.

    Curvature observations are aggregated into spatial bins
    using the median, then smoothed with a Gaussian filter.

    Missing spatial intervals are preserved as NaN.

    Parameters
    ----------
    imu : pandas.DataFrame
        IMU observations containing ChainageMeters and
        CurvaturePerMeter.
    start_s, end_s : float
        Chainage interval [m].
    step : float
        Output chainage spacing [m].
    smoothing_length : float
        Gaussian smoothing standard deviation [m].
    min_samples : int
        Minimum IMU observations per spatial bin.
    max_gap : float
        Maximum gap allowed for spatial interpolation [m].

    Returns
    -------
    pandas.DataFrame
        Regularly sampled curvature profile with columns:
        ChainageMeters, CurvaturePerMeter, SampleCount.
    """

    if step <= 0:
        raise ValueError("step must be positive.")

    if end_s <= start_s:
        raise ValueError("end_s must be greater than start_s.")

    if smoothing_length < 0:
        raise ValueError(
            "smoothing_length cannot be negative."
        )

    if min_samples < 1:
        raise ValueError(
            "min_samples must be at least 1."
        )

    if max_gap < 0:
        raise ValueError(
            "max_gap cannot be negative."
        )

    required = [
        "ChainageMeters",
        "CurvaturePerMeter",
    ]

    missing = [
        column
        for column in required
        if column not in imu.columns
    ]

    if missing:
        raise ValueError(
            f"Missing IMU columns: {missing}"
        )

    # Select valid observations
    df = imu[required].copy()

    for column in required:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df = df.dropna(subset=required)

    df = df[
        np.isfinite(df["ChainageMeters"])
        & np.isfinite(df["CurvaturePerMeter"])
        & df["ChainageMeters"].between(start_s, end_s)
    ].copy()

    # Regular chainage grid
    grid = np.arange(
        start_s,
        end_s + step * 0.5,
        step,
        dtype=np.float64,
    )

    result = pd.DataFrame({
        "ChainageMeters": grid,
        "CurvaturePerMeter": np.full(
            len(grid),
            np.nan,
        ),
        "SampleCount": np.zeros(
            len(grid),
            dtype=np.int32,
        ),
    })

    if df.empty:
        return result

    # Assign observations to nearest spatial bin
    chainage = df[
        "ChainageMeters"
    ].to_numpy(dtype=np.float64)

    curvature = df[
        "CurvaturePerMeter"
    ].to_numpy(dtype=np.float64)

    indices = np.rint(
        (chainage - start_s) / step
    ).astype(np.int64)

    indices = np.clip(
        indices,
        0,
        len(grid) - 1,
    )

    grouped = pd.DataFrame({
        "bin": indices,
        "curvature": curvature,
    }).groupby("bin")["curvature"]

    median = grouped.median()
    counts = grouped.size()

    valid_bins = (
        counts >= min_samples
    )

    valid_indices = counts.index[
        valid_bins
    ].to_numpy(dtype=np.int64)

    result.loc[
        valid_indices,
        "CurvaturePerMeter",
    ] = median.loc[
        valid_indices
    ].to_numpy()

    result.loc[
        counts.index,
        "SampleCount",
    ] = counts.to_numpy(dtype=np.int32)

    # Spatial interpolation across short gaps only
    values = result[
        "CurvaturePerMeter"
    ].to_numpy(dtype=np.float64, copy=True)

    valid = np.isfinite(values)

    if np.sum(valid) < 2:
        return result

    valid_positions = np.flatnonzero(valid)

    for left, right in zip(
        valid_positions[:-1],
        valid_positions[1:],
    ):

        gap = (
            grid[right] - grid[left]
        )

        if gap <= max_gap:

            values[left:right + 1] = np.interp(
                grid[left:right + 1],
                [grid[left], grid[right]],
                [values[left], values[right]],
            )

    # Smooth contiguous valid intervals independently.
    # This prevents smoothing across long missing intervals.
    valid = np.isfinite(values)

    boundaries = np.diff(
        np.concatenate((
            [False],
            valid,
            [False],
        )).astype(np.int8)
    )

    starts = np.flatnonzero(boundaries == 1)
    ends = np.flatnonzero(boundaries == -1)

    sigma = smoothing_length / step

    if sigma > 0:

        for first, last in zip(starts, ends):

            if last - first < 3:
                continue

            values[first:last] = gaussian_filter1d(
                values[first:last],
                sigma=sigma,
                mode="nearest",
            )

    result["CurvaturePerMeter"] = values

    return result

def imu_to_curvature_profile(
    imu_profile: pd.DataFrame,
) -> CurvatureProfile:
    """
    Convert resampled IMU curvature to CurvatureProfile.

    RMS is set to NaN because IMU curvature is not obtained
    from local polynomial fitting.
    """

    distance = imu_profile[
        "ChainageMeters"
    ].to_numpy(dtype=np.float64)

    curvature = imu_profile[
        "CurvaturePerMeter"
    ].to_numpy(dtype=np.float64)

    point_count = imu_profile[
        "SampleCount"
    ].to_numpy(dtype=np.int32)


    radius = np.full(
        len(curvature),
        np.inf,
        dtype=np.float64,
    )

    nonzero = np.abs(curvature) > 1e-10

    radius[nonzero] = (
        1.0 / np.abs(curvature[nonzero])
    )

    rms = np.full(
        len(curvature),
        np.nan,
        dtype=np.float64,
    )

    return CurvatureProfile(
        distance=distance,
        curvature=curvature,
        radius=radius,
        rms=rms,
        point_count=point_count,
    )