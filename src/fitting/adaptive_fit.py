from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from src.models.trajectory import Trajectory
from src.processing.curvature_segmentation import (
    CurvatureSegment,
)


@dataclass
class FittedElement:
    """
    Independently fitted geometric element.

    The element is not constrained to be tangent
    to neighboring elements.
    """

    start_distance: float
    end_distance: float

    element_type: str

    rms: float
    max_residual: float
    point_count: int

    curvature: float

    # Line parameters
    line_point: NDArray[np.float64] | None = None
    line_direction: NDArray[np.float64] | None = None

    # Circle parameters
    center: NDArray[np.float64] | None = None
    radius: float = np.inf

    @property
    def length(self) -> float:
        """Approximate element length along the trajectory."""
        return self.end_distance - self.start_distance


def fit_line(
    points: NDArray[np.float64],
) -> FittedElement:
    """
    Fit an orthogonal regression line using PCA.
    """

    origin = np.mean(points, axis=0)

    centered = points - origin

    _, _, vh = np.linalg.svd(
        centered,
        full_matrices=False,
    )

    direction = vh[0]

    normal = np.array([
        -direction[1],
        direction[0],
    ])

    residuals = centered @ normal

    rms = float(
        np.sqrt(np.mean(residuals**2))
    )

    return FittedElement(
        start_distance=0.0,
        end_distance=0.0,
        element_type="line",
        rms=rms,
        max_residual=float(np.max(np.abs(residuals))),
        point_count=len(points),
        curvature=0.0,
        line_point=origin,
        line_direction=direction,
    )


def fit_circle(
    points: NDArray[np.float64],
    curvature_sign: float = 1.0,
) -> FittedElement:
    """
    Fit a circle by minimizing radial residuals.

    The initial circle is estimated algebraically.
    """

    origin = np.mean(points, axis=0)

    centered = points - origin

    x = centered[:, 0]
    y = centered[:, 1]

    A = np.column_stack([
        2.0 * x,
        2.0 * y,
        np.ones(len(points)),
    ])

    b = x**2 + y**2

    parameters, _, _, _ = np.linalg.lstsq(
        A,
        b,
        rcond=None,
    )

    cx, cy, c = parameters

    radius_squared = cx**2 + cy**2 + c

    if radius_squared <= 0:
        raise ValueError("Invalid initial circle radius.")

    initial_radius = np.sqrt(radius_squared)

    initial = np.array([
        cx,
        cy,
        initial_radius,
    ])

    def residual_function(parameters):

        center_x, center_y, radius = parameters

        distances = np.hypot(
            x - center_x,
            y - center_y,
        )

        return distances - radius

    result = least_squares(
        residual_function,
        initial,
        bounds=(
            [-np.inf, -np.inf, 0.001],
            [np.inf, np.inf, np.inf],
        ),
    )

    cx, cy, radius = result.x

    residuals = result.fun

    rms = float(
        np.sqrt(np.mean(residuals**2))
    )

    curvature = (
        np.sign(curvature_sign) / radius
    )

    return FittedElement(
        start_distance=0.0,
        end_distance=0.0,
        element_type="arc",
        rms=rms,
        max_residual=float(np.max(np.abs(residuals))),
        point_count=len(points),
        curvature=float(curvature),
        center=origin + np.array([cx, cy]),
        radius=float(radius),
    )


def fit_element(
    points: NDArray[np.float64],
    segment_type: str,
) -> FittedElement:
    """
    Fit the geometric element suggested by segmentation.
    """

    if segment_type == "line":
        return fit_line(points)

    if segment_type == "left_arc":
        return fit_circle(points, curvature_sign=1.0)

    if segment_type == "right_arc":
        return fit_circle(points, curvature_sign=-1.0)

    raise ValueError(
        f"Unsupported segment type: {segment_type}"
    )


def adaptive_fit(
    trajectory: Trajectory,
    segments: list[CurvatureSegment],
    segment_id: int = 0,
    max_rms: float = 0.10,
    min_length: float = 30.0,
    min_points: int = 6,
    max_depth: int = 5,
) -> list[FittedElement]:
    """
    Adaptively fit independent lines and circles.

    Segments with RMS exceeding max_rms are split
    recursively, provided sufficient observations exist.

    Parameters
    ----------
    trajectory : Trajectory
        Input GNSS trajectory.
    segments : list[CurvatureSegment]
        Initial curvature-based segmentation.
    segment_id : int
        Trajectory segment to process.
    max_rms : float
        Maximum acceptable fitting RMS [m].
    min_length : float
        Minimum length of a fitted element [m].
    min_points : int
        Minimum number of observations per element.
    max_depth : int
        Maximum recursive subdivision depth.

    Returns
    -------
    list[FittedElement]
        Independently fitted geometric elements.
    """

    trajectory_segment = trajectory.get_segment(segment_id)

    s = trajectory_segment.distance
    points = trajectory_segment.coordinates

    results = []

    def fit_recursive(
        start_distance: float,
        end_distance: float,
        segment_type: str,
        depth: int,
    ):

        mask = (
            (s >= start_distance)
            & (s < end_distance)
        )

        selected = points[mask]

        if len(selected) < min_points:
            return

        try:
            fitted = fit_element(
                selected,
                segment_type,
            )

        except (ValueError, np.linalg.LinAlgError):
            return

        fitted.start_distance = start_distance
        fitted.end_distance = end_distance

        length = end_distance - start_distance

        should_split = (
            fitted.rms > max_rms
            and length >= 2.0 * min_length
            and len(selected) >= 2 * min_points
            and depth < max_depth
        )

        if not should_split:
            results.append(fitted)
            return

        midpoint = (
            start_distance + end_distance
        ) / 2.0

        fit_recursive(
            start_distance,
            midpoint,
            segment_type,
            depth + 1,
        )

        fit_recursive(
            midpoint,
            end_distance,
            segment_type,
            depth + 1,
        )

    for segment in segments:

        fit_recursive(
            segment.start_distance,
            segment.end_distance,
            segment.segment_type,
            depth=0,
        )

    return results