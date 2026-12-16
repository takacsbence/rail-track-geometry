from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.models.trajectory import Trajectory

from src.geometry.line import (
    Line,
    fit_line,
)

from src.geometry.circular_arc import (
    CircularArc,
    fit_circular_arc,
)

from src.processing.curvature_segmentation import (
    CurvatureSegment,
)


@dataclass
class FittedElement:
    """
    Result of fitting a geometric element to GNSS observations.
    """

    segment: CurvatureSegment

    geometry: Line | CircularArc

    rms: float
    max_residual: float

    point_count: int

    residuals: NDArray[np.float64]


def fit_initial_alignment(
    trajectory: Trajectory,
    segments: list[CurvatureSegment],
    segment_id: int = 0,
    min_points: int = 5,
) -> list[FittedElement]:
    """
    Independently fit lines and circular arcs to trajectory segments.

    Parameters
    ----------
    trajectory : Trajectory
        Input GNSS trajectory.
    segments : list[CurvatureSegment]
        Initial segmentation results.
    segment_id : int
        Trajectory segment to process.
    min_points : int
        Minimum number of GNSS observations per element.

    Returns
    -------
    list[FittedElement]
        Independently fitted geometric elements.
    """

    trajectory_segment = trajectory.get_segment(
        segment_id
    )

    s = trajectory_segment.distance

    points = trajectory_segment.coordinates

    fitted_elements = []

    for segment in segments:

        mask = (
            (s >= segment.start_distance)
            & (s < segment.end_distance)
        )

        selected_points = points[mask]

        if len(selected_points) < min_points:
            continue

        try:

            if segment.segment_type == "line":

                geometry, residuals = fit_line(
                    selected_points
                )

            elif segment.segment_type in (
                "left_arc",
                "right_arc",
            ):

                geometry, residuals = fit_circular_arc(
                    selected_points,
                    curvature_hint=segment.mean_curvature)
            else:
                continue

        except (ValueError, RuntimeError) as exc:

            print(
                f"Skipping segment "
                f"{segment.start_distance:.1f}-"
                f"{segment.end_distance:.1f} m: {exc}"
            )

            continue

        rms = float(
            np.sqrt(np.mean(residuals**2))
        )

        max_residual = float(
            np.max(np.abs(residuals))
        )

        fitted_elements.append(
            FittedElement(
                segment=segment,
                geometry=geometry,
                rms=rms,
                max_residual=max_residual,
                point_count=len(selected_points),
                residuals=residuals,
            )
        )

    return fitted_elements