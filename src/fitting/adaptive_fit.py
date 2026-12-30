from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from src.geometry.clothoid import Clothoid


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

    # Clothoid parameters
    start_curvature: float | None = None
    end_curvature: float | None = None

    start_point: NDArray[np.float64] | None = None
    start_heading: float | None = None

    @property
    def length(self) -> float:
        """Approximate element length along the trajectory."""
        return self.end_distance - self.start_distance

def estimate_turn_sign(
    points: NDArray[np.float64],
) -> float:
    """
    Estimate signed turning direction from ordered points.

    Positive: left turn.
    Negative: right turn.
    """

    p0 = points[0]
    p1 = points[len(points) // 2]
    p2 = points[-1]

    v1 = p1 - p0
    v2 = p2 - p1

    cross = (
        v1[0] * v2[1]
        - v1[1] * v2[0]
    )

    return 1.0 if cross >= 0.0 else -1.0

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

def fit_clothoid(
    points: NDArray[np.float64],
    chainages: NDArray[np.float64],
    start_distance: float,
    end_distance: float,
    initial_start_curvature: float,
    initial_end_curvature: float,
    max_curvature: float = 0.05,
    f_scale: float = 0.05,
) -> FittedElement:
    """
    Fit a finite clothoid to GNSS observations.

    The clothoid length is fixed from the IMU segmentation.
    Start position, heading and endpoint curvatures are optimized.

    Parameters
    ----------
    points : ndarray, shape (N, 2)
        GNSS coordinates [m].
    chainages : ndarray, shape (N,)
        Original GNSS trajectory chainages [m].
    start_distance, end_distance : float
        Clothoid interval boundaries [m].
    initial_start_curvature, initial_end_curvature : float
        Initial signed curvatures from IMU [1/m].
    max_curvature : float
        Maximum absolute endpoint curvature [1/m].
    f_scale : float
        Robust loss scale [m].

    Returns
    -------
    FittedElement
        Independently fitted clothoid.
    """

    points = np.asarray(points, dtype=np.float64)
    chainages = np.asarray(chainages, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Points must have shape (N, 2).")

    if chainages.shape != (len(points),):
        raise ValueError("Chainages must match points.")

    if len(points) < 6:
        raise ValueError("At least six points are required.")

    if not np.all(np.isfinite(points)):
        raise ValueError("Point coordinates must be finite.")

    if not np.all(np.isfinite(chainages)):
        raise ValueError("Chainages must be finite.")

    length = end_distance - start_distance

    if length <= 0:
        raise ValueError("Invalid clothoid length.")

    local_s = np.clip(
        chainages - start_distance,
        0.0,
        length,
    )

    # --------------------------------------------------
    # 1. Initial heading from GNSS trajectory
    # --------------------------------------------------

    direction = points[-1] - points[0]

    norm = np.linalg.norm(direction)

    if norm < 1e-6:
        raise ValueError("Degenerate GNSS geometry.")

    initial_heading = np.arctan2(
        direction[1],
        direction[0],
    )

    # Estimate start position by extrapolation
    initial_start = (
        points[0]
        - local_s[0] * np.array([
            np.cos(initial_heading),
            np.sin(initial_heading),
        ])
    )

    # --------------------------------------------------
    # 2. Initial parameters
    # --------------------------------------------------

    initial = np.array([
        initial_start[0],
        initial_start[1],
        initial_heading,
        initial_start_curvature,
        initial_end_curvature,
    ])

    lower = np.array([
        -np.inf,
        -np.inf,
        -np.inf,
        -max_curvature,
        -max_curvature,
    ])

    upper = np.array([
        np.inf,
        np.inf,
        np.inf,
        max_curvature,
        max_curvature,
    ])

    # --------------------------------------------------
    # 3. Least-squares residual function
    # --------------------------------------------------

    def residual_function(parameters):

        e0, n0, heading, k0, k1 = parameters

        clothoid = Clothoid(
            start=np.array([e0, n0]),
            heading=heading,
            length=length,
            start_curvature=k0,
            end_curvature=k1,
        )

        predicted = np.array([
            clothoid.position(float(s))
            for s in local_s
        ])

        residuals = predicted - points

        return residuals.ravel()

    # --------------------------------------------------
    # 4. Optimize
    # --------------------------------------------------

    result = least_squares(
        residual_function,
        initial,
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=f_scale,
        max_nfev=1000,
    )

    e0, n0, heading, k0, k1 = result.x

    fitted_clothoid = Clothoid(
        start=np.array([e0, n0]),
        heading=heading,
        length=length,
        start_curvature=k0,
        end_curvature=k1,
    )

    # --------------------------------------------------
    # 5. Evaluate fitted geometry
    # --------------------------------------------------

    predicted = np.array([
        fitted_clothoid.position(float(s))
        for s in local_s
    ])

    residual_vectors = predicted - points

    distances = np.linalg.norm(
        residual_vectors,
        axis=1,
    )

    rms = float(
        np.sqrt(np.mean(distances**2))
    )

    max_residual = float(
        np.max(distances)
    )

    return FittedElement(
        start_distance=start_distance,
        end_distance=end_distance,
        element_type="clothoid",
        rms=rms,
        max_residual=max_residual,
        point_count=len(points),
        curvature=float(0.5 * (k0 + k1)),
        start_curvature=float(k0),
        end_curvature=float(k1),
        start_point=np.array([e0, n0]),
        start_heading=float(heading),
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

def fit_best_element(
    points: NDArray[np.float64],
    min_improvement: float = 0.30,
    max_radius: float = 2000.0,
    debug: bool = False,
) -> FittedElement:
    """
    Select the best line or circular arc model.

    A circular arc is accepted only if it improves the
    line RMS sufficiently and has a reasonable radius.
    """

    line = fit_line(points)

    candidates = []

    for sign in (1.0, -1.0):
        try:
            turn_sign = estimate_turn_sign(points)

            arc = fit_circle(
                points,
                curvature_sign=turn_sign,
            )

            if (
                    np.isfinite(arc.rms)
                    and np.isfinite(arc.radius)
                    and abs(arc.radius) <= max_radius
            ):
                candidates.append(arc)

        except (ValueError, np.linalg.LinAlgError):
            pass

    if not candidates:
        if debug:
            print(
                f"Model selection: LINE "
                f"RMS={line.rms:.4f} m "
                f"(no valid arcs)"
            )

        return line

    best_arc = min(
        candidates,
        key=lambda element: element.rms,
    )

    if not np.isfinite(line.rms):
        selected = best_arc
        improvement = np.nan

    elif line.rms <= 0:
        selected = line
        improvement = 0.0

    else:
        improvement = (
            line.rms - best_arc.rms
        ) / line.rms

        selected = (
            best_arc
            if improvement >= min_improvement
            else line
        )

    if debug:
        print(
            f"Model selection: "
            f"LINE RMS={line.rms:.4f} m | "
            f"ARC RMS={best_arc.rms:.4f} m | "
            f"ARC k={best_arc.curvature:+.7f} 1/m | "
            f"ARC R={best_arc.radius:.2f} m | "
            f"Improvement={improvement:.1%} | "
            f"Selected={selected.element_type}"
        )

    return selected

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
            print(
                f"\nFitting section: "
                f"{start_distance:.1f} - "
                f"{end_distance:.1f} m "
                f"(initial type: {segment_type})"
            )

            fitted = fit_best_element(
                selected,
                min_improvement=0.30,
                max_radius=2000.0,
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