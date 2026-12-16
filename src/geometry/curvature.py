from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.models.trajectory import Trajectory


@dataclass
class CurvatureProfile:
    """
    Local curvature estimates along a trajectory segment.
    """

    distance: NDArray[np.float64]
    curvature: NDArray[np.float64]
    radius: NDArray[np.float64]
    rms: NDArray[np.float64]
    point_count: NDArray[np.int32]


def fit_circle(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> tuple[float, float]:
    """
    Fit a circle using linear least squares.

    Returns
    -------
    radius : float
        Estimated circle radius in meters.
    rms : float
        RMS radial residual in meters.
    """

    x0 = np.mean(x)
    y0 = np.mean(y)

    xx = x - x0
    yy = y - y0

    A = np.column_stack(
        (
            2.0 * xx,
            2.0 * yy,
            np.ones_like(xx),
        )
    )

    b = xx**2 + yy**2

    parameters, _, rank, _ = np.linalg.lstsq(
        A,
        b,
        rcond=None,
    )

    if rank < 3:
        return np.inf, np.nan

    cx, cy, c = parameters

    radius_squared = cx**2 + cy**2 + c

    if radius_squared <= 0:
        return np.inf, np.nan

    radius = np.sqrt(radius_squared)

    radial_distances = np.hypot(
        xx - cx,
        yy - cy,
    )

    residuals = radial_distances - radius

    rms = np.sqrt(np.mean(residuals**2))

    return float(radius), float(rms)


def estimate_turn_direction(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> float:
    """
    Estimate the sign of the local turning direction.

    Positive: counterclockwise turn.
    Negative: clockwise turn.
    """

    dx = np.diff(x)
    dy = np.diff(y)

    cross = (
        dx[:-1] * dy[1:]
        - dy[:-1] * dx[1:]
    )

    value = np.sum(cross)

    return float(np.sign(value))


def estimate_curvature(
    trajectory: Trajectory,
    segment_id: int = 0,
    window_length: float = 50.0,
    step: float = 5.0,
    min_points: int = 5,
) -> CurvatureProfile:
    """
    Estimate local curvature using moving-window circle fitting.

    Parameters
    ----------
    trajectory : Trajectory
        Input GNSS trajectory.
    segment_id : int
        Segment to process.
    window_length : float
        Moving-window length in meters.
    step : float
        Distance between consecutive estimation positions.
    min_points : int
        Minimum number of observations in each window.

    Returns
    -------
    CurvatureProfile
        Estimated curvature profile.
    """

    segment = trajectory.get_segment(segment_id)

    s = segment.distance
    x = segment.e
    y = segment.n

    half_window = window_length / 2.0

    centers = np.arange(
        half_window,
        segment.length - half_window + 1e-9,
        step,
    )

    curvature = np.full(
        len(centers),
        np.nan,
    )

    radius = np.full(
        len(centers),
        np.nan,
    )

    rms = np.full(
        len(centers),
        np.nan,
    )

    point_count = np.zeros(
        len(centers),
        dtype=np.int32,
    )

    for i, center in enumerate(centers):

        mask = (
            (s >= center - half_window)
            & (s <= center + half_window)
        )

        xx = x[mask]
        yy = y[mask]

        point_count[i] = len(xx)

        if len(xx) < min_points:
            continue

        r, fit_rms = fit_circle(xx, yy)

        if not np.isfinite(r):
            continue

        direction = estimate_turn_direction(
            xx,
            yy,
        )

        curvature[i] = direction / r
        radius[i] = r
        rms[i] = fit_rms

    return CurvatureProfile(
        distance=centers,
        curvature=curvature,
        radius=radius,
        rms=rms,
        point_count=point_count,
    )

def fit_local_polynomial(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> tuple[float, float]:
    """
    Estimate signed curvature using a local quadratic polynomial.

    The local coordinate system is determined by PCA.
    Its X axis follows the trajectory direction.

    Parameters
    ----------
    x, y : ndarray
        Ordered trajectory coordinates in meters.

    Returns
    -------
    curvature : float
        Signed curvature in 1/m.
    rms : float
        RMS residual in meters.
    """

    if len(x) < 3:
        return np.nan, np.nan

    points = np.column_stack((x, y))

    # Translate coordinates to the local centroid
    origin = np.mean(points, axis=0)
    centered = points - origin

    # Principal component analysis
    _, _, vh = np.linalg.svd(
        centered,
        full_matrices=False,
    )

    tangent = vh[0]

    # Orient the local X axis along the trajectory
    direction = points[-1] - points[0]

    if np.dot(tangent, direction) < 0:
        tangent = -tangent

    # Left-hand normal vector
    normal = np.array([
        -tangent[1],
        tangent[0],
    ])

    # Transform points into local coordinates
    local_x = centered @ tangent
    local_y = centered @ normal

    # Fit quadratic polynomial
    coefficients = np.polyfit(
        local_x,
        local_y,
        deg=2,
    )

    a2, a1, a0 = coefficients

    # Evaluate curvature at the local origin
    curvature = (
        2.0 * a2
        / (1.0 + a1**2) ** 1.5
    )

    # Calculate fitting residuals
    fitted_y = np.polyval(
        coefficients,
        local_x,
    )

    residuals = local_y - fitted_y

    rms = np.sqrt(
        np.mean(residuals**2)
    )

    return float(curvature), float(rms)

def estimate_curvature_polynomial(
    trajectory: Trajectory,
    segment_id: int = 0,
    window_length: float = 50.0,
    step: float = 5.0,
    min_points: int = 5,
) -> CurvatureProfile:
    """
    Estimate local curvature using moving-window
    quadratic polynomial fitting.
    """

    segment = trajectory.get_segment(segment_id)

    s = segment.distance
    x = segment.e
    y = segment.n

    half_window = window_length / 2.0

    centers = np.arange(
        half_window,
        segment.length - half_window + 1e-9,
        step,
    )

    curvature = np.full(
        len(centers),
        np.nan,
    )

    radius = np.full(
        len(centers),
        np.nan,
    )

    rms = np.full(
        len(centers),
        np.nan,
    )

    point_count = np.zeros(
        len(centers),
        dtype=np.int32,
    )

    for i, center in enumerate(centers):

        mask = (
            (s >= center - half_window)
            & (s <= center + half_window)
        )

        xx = x[mask]
        yy = y[mask]

        point_count[i] = len(xx)

        if len(xx) < min_points:
            continue

        kappa, fit_rms = fit_local_polynomial(
            xx,
            yy,
        )

        if not np.isfinite(kappa):
            continue

        curvature[i] = kappa
        rms[i] = fit_rms

        if abs(kappa) > 1e-10:
            radius[i] = 1.0 / abs(kappa)
        else:
            radius[i] = np.inf

    return CurvatureProfile(
        distance=centers,
        curvature=curvature,
        radius=radius,
        rms=rms,
        point_count=point_count,
    )
