from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class Line:
    """
    Two-dimensional line represented by a point and a unit direction.
    """

    point: NDArray[np.float64]
    direction: NDArray[np.float64]

    @property
    def normal(self) -> NDArray[np.float64]:
        """Return the left-hand unit normal vector."""

        return np.array([
            -self.direction[1],
            self.direction[0],
        ])

    @property
    def heading(self) -> float:
        """Return line heading in radians."""

        return float(np.arctan2(
            self.direction[1],
            self.direction[0],
        ))

    def project(
        self,
        points: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Project points onto the infinite line.
        """

        points = np.asarray(points, dtype=np.float64)

        delta = points - self.point

        t = delta @ self.direction

        return (
            self.point
            + t[:, None] * self.direction
        )

    def residuals(
        self,
        points: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Return signed perpendicular distances to the line.
        """

        points = np.asarray(points, dtype=np.float64)

        return (
            points - self.point
        ) @ self.normal


def fit_line(
    points: NDArray[np.float64],
) -> tuple[Line, NDArray[np.float64]]:
    """
    Fit a 2D line using total least squares (PCA).

    Parameters
    ----------
    points : ndarray, shape (N, 2)
        Ordered measured coordinates.

    Returns
    -------
    line : Line
        Fitted infinite line.
    residuals : ndarray
        Signed perpendicular residuals in meters.
    """

    points = np.asarray(
        points,
        dtype=np.float64,
    )

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Points must have shape (N, 2).")

    if len(points) < 2:
        raise ValueError("At least two points are required.")

    centroid = np.mean(points, axis=0)

    centered = points - centroid

    _, singular_values, vh = np.linalg.svd(
        centered,
        full_matrices=False,
    )

    if singular_values[0] < 1e-10:
        raise ValueError("Points have insufficient spatial extent.")

    direction = vh[0]

    # Orient the line along the measurement direction.
    travel_direction = points[-1] - points[0]

    if np.dot(direction, travel_direction) < 0:
        direction = -direction

    line = Line(
        point=centroid,
        direction=direction,
    )

    residuals = line.residuals(points)

    return line, residuals