from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from scipy.optimize import least_squares


@dataclass
class CircularArc:
    """
    Two-dimensional circular arc.

    Angles are expressed in radians.
    Positive sweep corresponds to counterclockwise travel.
    """

    center: NDArray[np.float64]
    radius: float

    start_angle: float
    sweep_angle: float

    @property
    def curvature(self) -> float:
        """Return signed curvature in 1/m."""

        if self.sweep_angle >= 0:
            return 1.0 / self.radius

        return -1.0 / self.radius

    @property
    def length(self) -> float:
        """Return arc length in meters."""

        return abs(self.sweep_angle) * self.radius

    @property
    def start_point(self) -> NDArray[np.float64]:
        """Return arc start coordinates."""

        return self.position(0.0)

    @property
    def end_point(self) -> NDArray[np.float64]:
        """Return arc end coordinates."""

        return self.position(self.length)

    def position(
        self,
        s: float,
    ) -> NDArray[np.float64]:
        """
        Evaluate arc coordinates at distance s.
        """

        angle = (
            self.start_angle
            + self.curvature * s
        )

        return self.center + self.radius * np.array([
            np.cos(angle),
            np.sin(angle),
        ])

    def heading(
        self,
        s: float,
    ) -> float:
        """
        Return tangent heading at distance s.
        """

        angle = (
            self.start_angle
            + self.curvature * s
        )

        if self.curvature > 0:
            return float(angle + np.pi / 2.0)

        return float(angle - np.pi / 2.0)

    def residuals(
        self,
        points: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Return signed radial residuals to the supporting circle.
        """

        points = np.asarray(points, dtype=np.float64)

        distances = np.linalg.norm(
            points - self.center,
            axis=1,
        )

        return distances - self.radius


def _initial_circle(
    points: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float]:
    """
    Calculate an algebraic initial circle estimate.
    """

    centroid = np.mean(points, axis=0)

    local = points - centroid

    x = local[:, 0]
    y = local[:, 1]

    A = np.column_stack([
        2.0 * x,
        2.0 * y,
        np.ones_like(x),
    ])

    b = x**2 + y**2

    parameters, _, rank, _ = np.linalg.lstsq(
        A,
        b,
        rcond=None,
    )

    if rank < 3:
        raise ValueError("Cannot determine initial circle.")

    cx, cy, c = parameters

    radius_squared = cx**2 + cy**2 + c

    if radius_squared <= 0:
        raise ValueError("Invalid initial circle radius.")

    center = centroid + np.array([cx, cy])

    radius = float(np.sqrt(radius_squared))

    return center, radius


def fit_circular_arc(
    points: NDArray[np.float64],
    curvature_hint: float | None = None,
) -> tuple[CircularArc, NDArray[np.float64]]:
    """
    Fit a circular arc to ordered 2D observations.

    Parameters
    ----------
    points : ndarray, shape (N, 2)
        Ordered measured coordinates.
    curvature_hint : float, optional
        Initial signed curvature estimate.

    Returns
    -------
    arc : CircularArc
        Fitted circular arc.
    residuals : ndarray
        Signed radial residuals in meters.
    """

    points = np.asarray(
        points,
        dtype=np.float64,
    )

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Points must have shape (N, 2).")

    if len(points) < 3:
        raise ValueError("At least three points are required.")

    # Work in a local coordinate system.
    origin = np.mean(points, axis=0)

    local_points = points - origin

    center0, radius0 = _initial_circle(local_points)

    def residual_function(parameters):

        cx, cy, radius = parameters

        distances = np.hypot(
            local_points[:, 0] - cx,
            local_points[:, 1] - cy,
        )

        return distances - radius

    result = least_squares(
        residual_function,
        x0=[
            center0[0],
            center0[1],
            radius0,
        ],
        bounds=(
            [-np.inf, -np.inf, 1e-6],
            [np.inf, np.inf, np.inf],
        ),
        loss="linear",
    )

    if not result.success:
        raise RuntimeError(
            f"Circle fitting failed: {result.message}"
        )

    cx, cy, radius = result.x

    center = origin + np.array([cx, cy])

    # Determine angles along the measured trajectory.
    relative = points - center

    angles = np.unwrap(
        np.arctan2(
            relative[:, 1],
            relative[:, 0],
        )
    )

    start_angle = float(angles[0])
    sweep_angle = float(angles[-1] - angles[0])

    # Use curvature hint to detect inconsistent orientation.
    if curvature_hint is not None:

        if (
            abs(curvature_hint) > 1e-10
            and np.sign(sweep_angle) != np.sign(curvature_hint)
        ):
            raise ValueError(
                "Fitted arc direction differs from curvature hint."
            )

    arc = CircularArc(
        center=center,
        radius=float(radius),
        start_angle=start_angle,
        sweep_angle=sweep_angle,
    )

    residuals = arc.residuals(points)

    return arc, residuals