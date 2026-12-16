import numpy as np

from src.models.trajectory import Trajectory
from src.models.alignment import (
    AlignmentElement,
    TrackAlignment,
)
from src.geometry.line import fit_line


def _get_signed_curvature(element) -> float:
    """
    Return signed curvature of an adaptively fitted element.

    The fitted element must provide either a signed curvature
    attribute or a circular geometry with a signed sweep angle.
    """

    if element.element_type == "line":
        return 0.0

    if hasattr(element, "curvature"):
        curvature = float(element.curvature)

        if not np.isfinite(curvature) or curvature == 0.0:
            raise ValueError("Invalid circular curvature.")

        return curvature

    if hasattr(element, "geometry"):
        geometry = element.geometry

        if (
            hasattr(geometry, "radius")
            and hasattr(geometry, "sweep_angle")
        ):
            radius = float(geometry.radius)
            sweep = float(geometry.sweep_angle)

            if radius <= 0.0 or not np.isfinite(radius):
                raise ValueError("Invalid circular radius.")

            if not np.isfinite(sweep) or sweep == 0.0:
                raise ValueError("Invalid circular sweep angle.")

            return float(np.sign(sweep) / radius)

    raise ValueError(
        "Cannot determine signed curvature of fitted arc."
    )


def _estimate_start_state(
    points: np.ndarray,
    distances: np.ndarray,
    start_distance: float,
    heading_window: float = 40.0,
) -> tuple[float, float, float]:
    """
    Estimate the initial position and heading from GNSS points.

    A local PCA line fit provides the initial heading.
    """

    mask = (
        (distances >= start_distance)
        & (distances <= start_distance + heading_window)
    )

    local_points = points[mask]

    if len(local_points) < 3:
        raise ValueError(
            "Insufficient GNSS points for initial heading."
        )

    line, _ = fit_line(local_points)

    # Interpolate the trajectory position at the requested start.
    start_e = np.interp(
        start_distance,
        distances,
        points[:, 0],
    )

    start_n = np.interp(
        start_distance,
        distances,
        points[:, 1],
    )

    return (
        float(start_e),
        float(start_n),
        float(line.heading),
    )


def build_initial_alignment(
    trajectory: Trajectory,
    fitted_elements: list,
    segment_id: int = 0,
    start_distance: float | None = None,
    end_distance: float | None = None,
    heading_window: float = 40.0,
    gap_tolerance: float = 1.0,
) -> TrackAlignment:
    """
    Build an initial G1-continuous track alignment from
    independently fitted geometric elements.

    Parameters
    ----------
    trajectory : Trajectory
        GNSS trajectory in EOV coordinates.
    fitted_elements : list
        Results returned by adaptive_fit().
    segment_id : int
        Trajectory segment identifier.
    heading_window : float
        Length used for initial heading estimation [m].
    gap_tolerance : float
        Maximum chainage discontinuity ignored [m].

    Returns
    -------
    TrackAlignment
        Initial continuous horizontal alignment.

    Notes
    -----
    Missing chainage intervals are temporarily represented
    by straight elements.

    This function does not perform global optimization.
    """

    if not fitted_elements:
        raise ValueError("No fitted geometric elements provided.")

    segment = trajectory.get_segment(segment_id)

    points = segment.coordinates
    distances = segment.distance

    # Sort fitted elements by chainage.
    fitted = sorted(
        fitted_elements,
        key=lambda element: element.start_distance,
    )

    # Use the beginning of the observed trajectory.
    start_distance = start_distance

    start_e, start_n, start_heading = _estimate_start_state(
        points=points,
        distances=distances,
        start_distance=start_distance,
        heading_window=heading_window,
    )

    alignment_elements = []

    current_distance = start_distance

    for fitted_element in fitted:

        element_start = float(
            fitted_element.start_distance
        )

        element_end = float(
            fitted_element.end_distance
        )

        if element_end <= element_start:
            raise ValueError(
                "Invalid fitted element chainage interval."
            )

        # Detect overlapping elements.
        if element_start < current_distance - gap_tolerance:
            raise ValueError(
                "Overlapping fitted geometric elements."
            )

        # Fill missing intervals with provisional straight lines.
        gap = element_start - current_distance

        if gap > gap_tolerance:

            alignment_elements.append(
                AlignmentElement(
                    length=gap,
                    curvature=0.0,
                )
            )

        # Preserve the fitted element's chainage length.
        length = element_end - element_start

        curvature = _get_signed_curvature(
            fitted_element
        )

        alignment_elements.append(
            AlignmentElement(
                length=length,
                curvature=curvature,
            )
        )

        current_distance = element_end

    # Extend the alignment to the last observed chainage.
    remaining = float(distances[-1]) - current_distance

    if remaining > gap_tolerance:

        alignment_elements.append(
            AlignmentElement(
                length=remaining,
                curvature=0.0,
            )
        )

    if not alignment_elements:
        raise ValueError(
            "Failed to construct alignment elements."
        )

    return TrackAlignment(
        start_e=start_e,
        start_n=start_n,
        start_heading=start_heading,
        elements=alignment_elements,
    )