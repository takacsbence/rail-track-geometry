import numpy as np

from src.models.trajectory import Trajectory
from src.models.alignment import (
    AlignmentElement,
    TrackAlignment,
)
from src.geometry.line import fit_line
from src.processing.curvature_segmentation import CurvatureSegment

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

def merge_consecutive_lines(
    elements: list[AlignmentElement],
) -> list[AlignmentElement]:
    """
    Merge consecutive straight alignment elements.

    Consecutive elements with zero curvature are replaced
    by a single straight element whose length is the sum
    of their lengths.

    Circular arcs are preserved unchanged.

    Parameters
    ----------
    elements : list[AlignmentElement]
        Ordered alignment elements.

    Returns
    -------
    list[AlignmentElement]
        Simplified alignment elements.
    """

    if not elements:
        return []

    merged = []

    for element in elements:

        if (
            merged
            and element.curvature == 0.0
            and merged[-1].curvature == 0.0
        ):

            previous = merged[-1]

            merged[-1] = AlignmentElement(
                length=previous.length + element.length,
                curvature=0.0,
            )

        else:
            merged.append(element)

    return merged

def build_initial_alignment(
    trajectory: Trajectory,
    fitted_elements: list,
    segment_id: int = 0,
    start_distance: float | None = None,
    end_distance: float | None = None,
    heading_window: float = 40.0,
    gap_tolerance: float = 1.0,
    curvature_segments: list[CurvatureSegment] | None = None,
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
    start_distance : float, optional
        Start chainage of the selected section [m].
        Defaults to the beginning of the trajectory segment.
    end_distance : float, optional
        End chainage of the selected section [m].
        Defaults to the end of the trajectory segment.
    heading_window : float
        Length used for initial heading estimation [m].
    gap_tolerance : float
        Tolerance for detecting chainage gaps [m].

    Returns
    -------
    TrackAlignment
        Initial G1-continuous horizontal alignment.

    Notes
    -----
    Fitted elements are clipped to the selected chainage range.
    Missing intervals are temporarily represented by straight
    elements.

    This function does not perform global optimization.
    """

    segment = trajectory.get_segment(segment_id)

    points = segment.coordinates
    distances = segment.distance

    # Resolve section boundaries.
    if start_distance is None:
        start_distance = float(distances[0])

    if end_distance is None:
        end_distance = float(distances[-1])

    start_distance = float(start_distance)
    end_distance = float(end_distance)

    if not np.isfinite(start_distance) or not np.isfinite(end_distance):
        raise ValueError("Section boundaries must be finite.")

    if not (
        distances[0] <= start_distance
        < end_distance <= distances[-1]
    ):
        raise ValueError(
            "Invalid section boundaries."
        )

    if heading_window <= 0.0:
        raise ValueError(
            "heading_window must be positive."
        )

    if gap_tolerance < 0.0:
        raise ValueError(
            "gap_tolerance must be non-negative."
        )

    # Select fitted elements overlapping the requested section.
    fitted = sorted(
        [
            element
            for element in fitted_elements
            if (
                element.end_distance > start_distance
                and element.start_distance < end_distance
            )
        ],
        key=lambda element: element.start_distance,
    )

    # Estimate the initial position and heading.
    start_e, start_n, start_heading = _estimate_start_state(
        points=points,
        distances=distances,
        start_distance=start_distance,
        heading_window=min(
            heading_window,
            end_distance - start_distance,
        ),
    )

    alignment_elements = []

    if curvature_segments is None:

        # Original GNSS-only behavior
        current_distance = start_distance

        for fitted_element in fitted:

            element_start = max(
                float(fitted_element.start_distance),
                start_distance,
            )

            element_end = min(
                float(fitted_element.end_distance),
                end_distance,
            )

            if element_end <= element_start:
                continue

            if element_start < current_distance - gap_tolerance:
                raise ValueError(
                    "Overlapping fitted geometric elements."
                )

            element_start = max(
                element_start,
                current_distance,
            )

            gap = element_start - current_distance

            if gap > 0.0:
                alignment_elements.append(
                    AlignmentElement(
                        length=float(gap),
                        curvature=0.0,
                    )
                )

            length = element_end - element_start

            if length <= 0.0:
                continue

            alignment_elements.append(
                AlignmentElement(
                    length=float(length),
                    curvature=float(
                        _get_signed_curvature(fitted_element)
                    ),
                )
            )

            current_distance = element_end

        remaining = end_distance - current_distance

        if remaining > 0.0:
            alignment_elements.append(
                AlignmentElement(
                    length=float(remaining),
                    curvature=0.0,
                )
            )

    else:

        # IMU-supported initialization
        imu_segments = sorted(
            curvature_segments,
            key=lambda segment: segment.start_distance,
        )

        current_distance = start_distance

        for imu_segment in imu_segments:

            element_start = max(
                float(imu_segment.start_distance),
                start_distance,
            )

            element_end = min(
                float(imu_segment.end_distance),
                end_distance,
            )

            if element_end <= element_start:
                continue

            if element_start < current_distance - gap_tolerance:
                raise ValueError(
                    "Overlapping IMU curvature segments."
                )

            element_start = max(
                element_start,
                current_distance,
            )

            if (
                element_start < 1300.0
                and element_end > 1000.0
            ):

                print()
                print(
                    f"IMU segment: "
                    f"{element_start:.1f} - "
                    f"{element_end:.1f} m "
                    f"({imu_segment.segment_type})"
                )

                for fitted_element in fitted:

                    overlap_start = max(
                        element_start,
                        fitted_element.start_distance,
                    )

                    overlap_end = min(
                        element_end,
                        fitted_element.end_distance,
                    )

                    overlap = max(
                        0.0,
                        overlap_end - overlap_start,
                    )

                    if overlap > 0.0:

                        print(
                            f"  GNSS: "
                            f"{fitted_element.start_distance:.1f} - "
                            f"{fitted_element.end_distance:.1f} m "
                            f"overlap={overlap:.1f} m "
                            f"k={_get_signed_curvature(fitted_element):+.6f}"
                        )


            # Fill any uncovered interval with a provisional line
            gap = element_start - current_distance

            if gap > 0.0:
                alignment_elements.append(
                    AlignmentElement(
                        length=float(gap),
                        curvature=0.0,
                    )
                )

            # Default: IMU-derived curvature
            curvature = (
                0.0
                if imu_segment.segment_type == "line"
                else float(imu_segment.mean_curvature)
            )

            # Use GNSS-fitted curvature when available
            best_overlap = 0.0

            for fitted_element in fitted:

                overlap_start = max(
                    element_start,
                    float(fitted_element.start_distance),
                )

                overlap_end = min(
                    element_end,
                    float(fitted_element.end_distance),
                )

                overlap = max(
                    0.0,
                    overlap_end - overlap_start,
                )

                if overlap > best_overlap:

                    best_overlap = overlap

                    curvature = float(
                        _get_signed_curvature(fitted_element)
                    )

            alignment_elements.append(
                AlignmentElement(
                    length=float(element_end - element_start),
                    curvature=curvature,
                )
            )

            current_distance = element_end

        remaining = end_distance - current_distance

        if remaining > 0.0:
            alignment_elements.append(
                AlignmentElement(
                    length=float(remaining),
                    curvature=0.0,
                )
            )

    # Merge consecutive straight elements
    alignment_elements = merge_consecutive_lines(
        alignment_elements
    )

    alignment = TrackAlignment(
        start_e=start_e,
        start_n=start_n,
        start_heading=start_heading,
        elements=alignment_elements,
    )

    # Verify total alignment length.
    expected_length = end_distance - start_distance

    if not np.isclose(
        alignment.length,
        expected_length,
        atol=1e-6,
        rtol=0.0,
    ):
        raise RuntimeError(
            "Constructed alignment length does not match "
            "the requested section length."
        )

    return alignment