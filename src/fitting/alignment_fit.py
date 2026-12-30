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


def _encode_lengths(
    lengths: NDArray[np.float64],
    min_length: float,
) -> NDArray[np.float64]:
    """
    Encode element lengths as sequential fractions.

    The total length remains fixed.
    """

    lengths = np.asarray(lengths, dtype=np.float64)

    n = len(lengths)

    free = np.sum(lengths) - n * min_length

    if free <= 0.0:
        raise ValueError("Insufficient total length.")

    fractions = []

    remaining = free

    for length in lengths[:-1]:

        fraction = (
            length - min_length
        ) / remaining

        fractions.append(fraction)

        remaining -= length - min_length

    return np.asarray(fractions)

def _decode_lengths(
    fractions: NDArray[np.float64],
    total_length: float,
    min_length: float,
) -> NDArray[np.float64]:
    """
    Decode sequential fractions into element lengths.
    """

    n = len(fractions) + 1

    free = total_length - n * min_length

    if free <= 0.0:
        raise ValueError("Insufficient total length.")

    lengths = []

    remaining = free

    for fraction in fractions:

        extra = fraction * remaining

        lengths.append(
            min_length + extra
        )

        remaining -= extra

    lengths.append(
        min_length + remaining
    )

    return np.asarray(lengths)


def _parameterize_g2(
    alignment: TrackAlignment,
    mode: str,
    min_element_length: float = 10.0,
) -> NDArray[np.float64]:
    """
    Parameterize a G2-continuous local alignment.

    CC:
        start_e, start_n, heading,
        first_length, peak_curvature

    CAC:
        start_e, start_n, heading,
        first_fraction, second_fraction, curvature
    """

    elements = alignment.elements

    parameters = [
        alignment.start_e,
        alignment.start_n,
        alignment.start_heading,
    ]

    if mode == "CC":

        if len(elements) != 2:
            raise ValueError("CC requires two elements.")

        parameters.extend([
            elements[0].length,
            elements[0].kappa_end,
        ])

    elif mode == "CAC":

        if len(elements) != 3:
            raise ValueError("CAC requires three elements.")

        total_length = alignment.length

        free_length = (
            total_length
            - 3.0 * min_element_length
        )

        if free_length <= 0.0:
            raise ValueError(
                "Insufficient total length for CAC."
            )

        l1 = elements[0].length
        la = elements[1].length

        first_fraction = (
            l1 - min_element_length
        ) / free_length

        remaining = (
            free_length * (1.0 - first_fraction)
        )

        second_fraction = (
            la - min_element_length
        ) / remaining

        parameters.extend([
            first_fraction,
            second_fraction,
            elements[1].curvature,
        ])

    elif mode in ("LAL", "LCCL", "LCACL"):

        expected_count = {
            "LAL": 3,
            "LCCL": 4,
            "LCACL": 5,
        }[mode]

        if len(elements) != expected_count:
            raise ValueError(
                f"{mode} requires {expected_count} elements."
            )

        lengths = np.array([
            element.length
            for element in elements
        ])

        fractions = _encode_lengths(
            lengths,
            min_element_length,
        )

        parameters.extend(
            fractions.tolist()
        )

        if mode == "LAL":
            kappa = elements[1].curvature

        elif mode == "LCCL":
            kappa = elements[1].kappa_end

        else:
            kappa = elements[2].curvature

        parameters.append(kappa)


    else:
        raise ValueError(
            f"Unsupported G2 mode: {mode}"
        )

    return np.asarray(
        parameters,
        dtype=np.float64,
    )

def _parameterize(
    alignment: TrackAlignment,
) -> tuple[NDArray[np.float64], list[str]]:
    """
    Convert an alignment into an optimization parameter vector.

    Parameters per element:
        line:     length
        arc:      length, curvature
        clothoid: length, start_curvature, end_curvature
    """

    parameters = [
        alignment.start_e,
        alignment.start_n,
        alignment.start_heading,
    ]

    element_types = []

    for element in alignment.elements:

        element_type = element.element_type
        element_types.append(element_type)

        parameters.append(element.length)

        if element_type == "arc":

            parameters.append(
                element.curvature
            )

        elif element_type == "clothoid":

            parameters.append(
                element.kappa_start
            )

            parameters.append(
                element.kappa_end
            )

    return (
        np.asarray(parameters, dtype=np.float64),
        element_types,
    )

def _build_alignment_g2(
    parameters: NDArray[np.float64],
    mode: str,
    total_length: float,
    min_element_length: float = 10.0,
) -> TrackAlignment:
    """
    Build a G2-continuous local alignment.

    Total alignment length is fixed.
    """

    start_e = float(parameters[0])
    start_n = float(parameters[1])
    heading = float(parameters[2])

    if mode == "CC":

        l1 = float(parameters[3])
        kappa = float(parameters[4])

        l2 = total_length - l1

        if (
            l1 < min_element_length
            or l2 < min_element_length
        ):
            raise ValueError(
                "Invalid CC element lengths."
            )

        elements = [
            AlignmentElement(
                length=l1,
                curvature=0.0,
                end_curvature=kappa,
            ),
            AlignmentElement(
                length=l2,
                curvature=kappa,
                end_curvature=0.0,
            ),
        ]

    elif mode == "CAC":

        first_fraction = float(parameters[3])
        second_fraction = float(parameters[4])
        kappa = float(parameters[5])

        free_length = (
            total_length
            - 3.0 * min_element_length
        )

        l1 = (
            min_element_length
            + first_fraction * free_length
        )

        remaining = (
            free_length * (1.0 - first_fraction)
        )

        la = (
            min_element_length
            + second_fraction * remaining
        )

        l2 = (
            min_element_length
            + (1.0 - second_fraction) * remaining
        )

        elements = [
            AlignmentElement(
                length=l1,
                curvature=0.0,
                end_curvature=kappa,
            ),
            AlignmentElement(
                length=la,
                curvature=kappa,
            ),
            AlignmentElement(
                length=l2,
                curvature=kappa,
                end_curvature=0.0,
            ),
        ]

    elif mode in ("LAL", "LCCL", "LCACL"):

        element_count = {
            "LAL": 3,
            "LCCL": 4,
            "LCACL": 5,
        }[mode]

        fraction_count = element_count - 1

        fractions = np.asarray(
            parameters[
                3:3 + fraction_count
            ],
            dtype=np.float64,
        )

        lengths = _decode_lengths(
            fractions=fractions,
            total_length=total_length,
            min_length=min_element_length,
        )

        kappa = float(
            parameters[3 + fraction_count]
        )

        if mode == "LAL":

            elements = [
                AlignmentElement(
                    length=lengths[0],
                    curvature=0.0,
                ),
                AlignmentElement(
                    length=lengths[1],
                    curvature=kappa,
                ),
                AlignmentElement(
                    length=lengths[2],
                    curvature=0.0,
                ),
            ]

        elif mode == "LCCL":

            elements = [
                AlignmentElement(
                    length=lengths[0],
                    curvature=0.0,
                ),
                AlignmentElement(
                    length=lengths[1],
                    curvature=0.0,
                    end_curvature=kappa,
                ),
                AlignmentElement(
                    length=lengths[2],
                    curvature=kappa,
                    end_curvature=0.0,
                ),
                AlignmentElement(
                    length=lengths[3],
                    curvature=0.0,
                ),
            ]

        elif mode == "LCACL":

            elements = [
                AlignmentElement(
                    length=lengths[0],
                    curvature=0.0,
                ),
                AlignmentElement(
                    length=lengths[1],
                    curvature=0.0,
                    end_curvature=kappa,
                ),
                AlignmentElement(
                    length=lengths[2],
                    curvature=kappa,
                ),
                AlignmentElement(
                    length=lengths[3],
                    curvature=kappa,
                    end_curvature=0.0,
                ),
                AlignmentElement(
                    length=lengths[4],
                    curvature=0.0,
                ),
            ]


    else:
        raise ValueError(
            f"Unsupported G2 mode: {mode}"
        )

    return TrackAlignment(
        start_e=start_e,
        start_n=start_n,
        start_heading=heading,
        elements=elements,
    )

def _build_alignment(
    parameters: NDArray[np.float64],
    element_types: list[str],
) -> TrackAlignment:
    """
    Reconstruct TrackAlignment from optimization parameters.
    """

    start_e = float(parameters[0])
    start_n = float(parameters[1])
    start_heading = float(parameters[2])

    elements = []

    index = 3

    for element_type in element_types:

        length = float(parameters[index])
        index += 1

        if element_type == "line":

            element = AlignmentElement(
                length=length,
                curvature=0.0,
            )

        elif element_type == "arc":

            curvature = float(parameters[index])
            index += 1

            element = AlignmentElement(
                length=length,
                curvature=curvature,
            )

        elif element_type == "clothoid":

            k0 = float(parameters[index])
            k1 = float(parameters[index + 1])

            index += 2

            element = AlignmentElement(
                length=length,
                curvature=k0,
                end_curvature=k1,
            )

        else:

            raise ValueError(
                f"Unsupported element type: {element_type}"
            )

        elements.append(element)

    return TrackAlignment(
        start_e=start_e,
        start_n=start_n,
        start_heading=start_heading,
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

def _residual_function_g2(
    parameters: NDArray[np.float64],
    points: NDArray[np.float64],
    mode: str,
    total_length: float,
    initial_start: NDArray[np.float64],
    start_position_sigma: float,
    min_element_length: float,
) -> NDArray[np.float64]:

    alignment = _build_alignment_g2(
        parameters=parameters,
        mode=mode,
        total_length=total_length,
        min_element_length=min_element_length,
    )

    projection = alignment.project_points(points)

    start_residuals = (
        parameters[:2] - initial_start
    ) / start_position_sigma

    return np.concatenate([
        projection.residuals,
        start_residuals,
    ])

def fit_alignment_g2(
    points: NDArray[np.float64],
    initial_alignment: TrackAlignment,
    mode: str,
    min_element_length: float = 10.0,
    max_curvature: float = 0.05,
    f_scale: float = 0.05,
    max_nfev: int = 2000,
    start_position_sigma: float = 1.0,
) -> AlignmentFitResult:
    """
    Fit a G2-continuous local CC or CAC alignment.

    Total alignment length is fixed.
    """


    points = np.asarray(points, dtype=np.float64)

    total_length = initial_alignment.length

    parameters = _parameterize_g2(
        initial_alignment,
        mode,
        min_element_length=min_element_length,
    )

    initial_start = parameters[:2].copy()

    if mode == "CC":

        lower_bounds = [
            -np.inf,
            -np.inf,
            -np.inf,
            min_element_length,
            -max_curvature,
        ]

        upper_bounds = [
            np.inf,
            np.inf,
            np.inf,
            total_length - min_element_length,
            max_curvature,
        ]

        parameter_scales = [
            1.0,
            1.0,
            0.01,
            10.0,
            0.001,
        ]



    elif mode == "CAC":
        if initial_alignment.length <= 3.0 * min_element_length:
            raise ValueError(
                "Total length is too short for CAC."
            )

        lower_bounds = [
            -np.inf,
            -np.inf,
            -np.inf,
            0.001,
            0.001,
            -max_curvature,
        ]

        upper_bounds = [
            np.inf,
            np.inf,
            np.inf,
            0.999,
            0.999,
            max_curvature,
        ]

        parameter_scales = [
            1.0,
            1.0,
            0.01,
            0.1,
            0.1,
            0.001,
        ]

    elif mode in ("LAL", "LCCL", "LCACL"):

        element_count = {
            "LAL": 3,
            "LCCL": 4,
            "LCACL": 5,
        }[mode]

        fraction_count = element_count - 1

        lower_bounds = (
            [-np.inf, -np.inf, -np.inf]
            + [0.001] * fraction_count
            + [-max_curvature]
        )

        upper_bounds = (
            [np.inf, np.inf, np.inf]
            + [0.999] * fraction_count
            + [max_curvature]
        )

        parameter_scales = (
            [1.0, 1.0, 0.01]
            + [0.1] * fraction_count
            + [0.001]
        )

    else:
        raise ValueError(f"Unsupported G2 mode: {mode}")

    initial_projection = initial_alignment.project_points(points)

    initial_rms = float(
        np.sqrt(np.mean(initial_projection.distances**2))
    )

    result = least_squares(
        fun=_residual_function_g2,
        x0=parameters,
        bounds=(lower_bounds, upper_bounds),
        args=(
            points,
            mode,
            total_length,
            initial_start,
            start_position_sigma,
            min_element_length,
        ),
        x_scale=parameter_scales,
        loss="soft_l1",
        f_scale=f_scale,
        max_nfev=max_nfev,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
    )

    fitted_alignment = _build_alignment_g2(
        result.x,
        mode,
        total_length,
        min_element_length=min_element_length,
    )

    projection = fitted_alignment.project_points(points)

    final_rms = float(
        np.sqrt(np.mean(projection.distances**2))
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

        # Curvature parameters
        if element_type == "arc":

            lower_bounds.append(-max_curvature)
            upper_bounds.append(max_curvature)

            parameter_scales.append(0.001)

        elif element_type == "clothoid":

            # Initial curvature
            lower_bounds.append(-max_curvature)
            upper_bounds.append(max_curvature)

            parameter_scales.append(0.001)

            # Final curvature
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