from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from src.models.alignment import (
    AlignmentElement,
    TrackAlignment,
)


@dataclass
class AlignmentFitResult:
    """
    Result of global horizontal alignment fitting.
    """

    alignment: TrackAlignment
    success: bool
    message: str

    initial_rms: float
    final_rms: float

    iterations: int

    residuals: NDArray[np.float64]
    distances: NDArray[np.float64]


def _parameterize(
    alignment: TrackAlignment,
) -> tuple[NDArray[np.float64], list[str]]:
    """
    Convert an alignment into an optimization parameter vector.
    """

    parameters = [
        alignment.start_e,
        alignment.start_n,
        alignment.start_heading,
    ]

    element_types = []

    for element in alignment.elements:

        element_types.append(element.element_type)

        parameters.append(element.length)

        if element.element_type == "arc":
            parameters.append(element.curvature)

    return (
        np.asarray(parameters, dtype=np.float64),
        element_types,
    )


def _build_alignment(
    parameters: NDArray[np.float64],
    element_types: list[str],
) -> TrackAlignment:
    """
    Reconstruct a TrackAlignment from optimization parameters.
    """

    start_e = parameters[0]
    start_n = parameters[1]
    start_heading = parameters[2]

    elements = []

    index = 3

    for element_type in element_types:

        length = float(parameters[index])
        index += 1

        if element_type == "line":
            curvature = 0.0
        else:
            curvature = float(parameters[index])
            index += 1

        elements.append(
            AlignmentElement(
                length=length,
                curvature=curvature,
            )
        )

    return TrackAlignment(
        start_e=float(start_e),
        start_n=float(start_n),
        start_heading=float(start_heading),
        elements=elements,
    )


def _residual_function(
    parameters: NDArray[np.float64],
    points: NDArray[np.float64],
    element_types: list[str],
) -> NDArray[np.float64]:
    """
    Compute orthogonal distances from GNSS points to alignment.
    """

    alignment = _build_alignment(
        parameters,
        element_types,
    )

    projection = alignment.project_points(points)

    return projection.residuals

def _residual_function_with_start_constraint(
    parameters,
    points,
    element_types,
    initial_start,
    start_position_sigma,
):
    """
    GNSS residuals with start-position regularization.
    """

    alignment = _build_alignment(
        parameters,
        element_types,
    )

    projection = alignment.project_points(
        points
    )

    # GNSS residuals
    residuals = projection.residuals

    # Start-position regularization
    start_residuals = (
        parameters[:2] - initial_start
    ) / start_position_sigma

    return np.concatenate(
        [
            residuals,
            start_residuals,
        ]
    )


def fit_alignment(
    points: NDArray[np.float64],
    initial_alignment: TrackAlignment,
    min_element_length: float = 10.0,
    max_curvature: float = 0.05,
    f_scale: float = 0.05,
    max_nfev: int = 2000,
    start_position_sigma: float = 0.10,
    min_length_factor: float = 0.5,
    max_length_factor: float = 1.5,
) -> AlignmentFitResult:
    """
    Fit a G1-continuous track alignment to GNSS observations.

    Parameters
    ----------
    points : ndarray, shape (N, 2)
        Measured EOV coordinates.
    initial_alignment : TrackAlignment
        Initial geometric alignment.
    min_element_length : float
        Minimum allowed element length [m].
    max_curvature : float
        Maximum absolute circular curvature [1/m].
    f_scale : float
        Robust loss scale [m].
    max_nfev : int
        Maximum number of function evaluations.

    Returns
    -------
    AlignmentFitResult
        Optimized alignment and fitting statistics.
    """

    points = np.asarray(points, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Points must have shape (N, 2).")

    if not (0.0 < min_length_factor <= 1.0):
        raise ValueError(
            "min_length_factor must be in (0, 1]."
        )

    if max_length_factor < 1.0:
        raise ValueError(
            "max_length_factor must be >= 1."
        )

    if min_element_length <= 0.0:
        raise ValueError(
            "min_element_length must be positive."
        )

    parameters, element_types = _parameterize(
        initial_alignment
    )

    lower_bounds = [
        -np.inf,
        -np.inf,
        -np.inf,
    ]

    upper_bounds = [
        np.inf,
        np.inf,
        np.inf,
    ]

    parameter_scales = [
        1.0,  # start_e
        1.0,  # start_n
        0.01,  # start_heading
    ]

    for element, element_type in zip(
            initial_alignment.elements,
            element_types,
    ):

        initial_length = float(element.length)

        # Element-specific length bounds
        lower_length = max(
            min_element_length,
            initial_length * min_length_factor,
        )

        upper_length = max(
            initial_length * max_length_factor,
            lower_length + 1e-6,
        )

        lower_bounds.append(lower_length)
        upper_bounds.append(upper_length)

        parameter_scales.append(10.0)

        # Arc curvature
        if element_type == "arc":
            lower_bounds.append(-max_curvature)
            upper_bounds.append(max_curvature)

            parameter_scales.append(0.001)

    initial_projection = (
        initial_alignment.project_points(points)
    )

    initial_rms = float(
        np.sqrt(
            np.mean(initial_projection.distances**2)
        )
    )

    initial_start = parameters[:2].copy()

    result = least_squares(
        fun=_residual_function_with_start_constraint,
        x0=parameters,
        bounds=(
            lower_bounds,
            upper_bounds,
        ),
        args=(
            points,
            element_types,
            initial_start,
            start_position_sigma,
        ),
        x_scale=parameter_scales,
        diff_step=1e-5,
        loss="soft_l1",
        f_scale=f_scale,
        max_nfev=max_nfev,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
        verbose=0,
    )

    fitted_alignment = _build_alignment(
        result.x,
        element_types,
    )

    projection = fitted_alignment.project_points(
        points
    )

    final_rms = float(
        np.sqrt(
            np.mean(projection.distances**2)
        )
    )

    return AlignmentFitResult(
        alignment=fitted_alignment,
        success=bool(result.success),
        message=str(result.message),
        initial_rms=initial_rms,
        final_rms=final_rms,
        iterations=int(result.nfev),
        residuals=projection.residuals,
        distances=projection.distances,
    )