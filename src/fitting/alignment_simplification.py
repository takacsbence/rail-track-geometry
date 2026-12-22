"""Conservative GNSS-validated simplification of adjacent same-turn arcs."""

import numpy as np
from numpy.typing import NDArray

from src.models.alignment import TrackAlignment, AlignmentElement
from src.fitting.alignment_fit import fit_alignment


def _alignment_metrics(alignment: TrackAlignment, points: NDArray[np.float64]) -> tuple[float, float]:
    distances = alignment.project_points(points).distances
    return float(np.sqrt(np.mean(distances**2))), float(np.max(distances))

def _local_merge_deviation(
    left: AlignmentElement,
    right: AlignmentElement,
    samples: int = 100,
) -> tuple[float, float]:
    """
    Compare two consecutive circular arcs with
    their equivalent single circular arc.

    The comparison is performed in a local
    coordinate system with:
        start position = (0, 0)
        start heading = 0

    Returns
    -------
    max_deviation : float
        Maximum geometric deviation [m].
    rms_deviation : float
        RMS geometric deviation [m].
    """

    L1 = float(left.length)
    L2 = float(right.length)

    k1 = float(left.curvature)
    k2 = float(right.curvature)

    total_length = L1 + L2

    merged_curvature = (
        k1 * L1 + k2 * L2
    ) / total_length

    chainages = np.linspace(
        0.0,
        total_length,
        samples,
    )

    deviations = np.zeros(
        len(chainages),
        dtype=np.float64,
    )

    # State at the boundary of the original arcs
    boundary_e, boundary_n, boundary_heading = (
        TrackAlignment._propagate(
            e=0.0,
            n=0.0,
            heading=0.0,
            length=L1,
            curvature=k1,
        )
    )

    for i, s in enumerate(chainages):

        # --------------------------------------
        # Original two-arc geometry
        # --------------------------------------

        if s <= L1:

            original_e, original_n, _ = (
                TrackAlignment._propagate(
                    e=0.0,
                    n=0.0,
                    heading=0.0,
                    length=float(s),
                    curvature=k1,
                )
            )

        else:

            original_e, original_n, _ = (
                TrackAlignment._propagate(
                    e=boundary_e,
                    n=boundary_n,
                    heading=boundary_heading,
                    length=float(s - L1),
                    curvature=k2,
                )
            )

        # --------------------------------------
        # Equivalent merged circular arc
        # --------------------------------------

        merged_e, merged_n, _ = (
            TrackAlignment._propagate(
                e=0.0,
                n=0.0,
                heading=0.0,
                length=float(s),
                curvature=merged_curvature,
            )
        )

        deviations[i] = np.hypot(
            original_e - merged_e,
            original_n - merged_n,
        )

    return (
        float(np.max(deviations)),
        float(
            np.sqrt(
                np.mean(deviations**2)
            )
        ),
    )

def simplify_alignment(
    alignment: TrackAlignment,
    points: NDArray[np.float64],
    max_rms: float = 0.07,
    max_max_increase: float = 0.05,
    max_rms_increase: float = 0.01,
    max_passes: int = 30,
    verbose: bool = True,
    max_candidates: int = 3,
    prefilter_rms_factor: float = 2.0,
    checkpoint_callback=None,
) -> TrackAlignment:
    """
    Simplify a track alignment by merging adjacent
    circular arcs with the same curvature sign.

    Candidate merges are first evaluated without
    optimization. Only the most promising candidates
    are globally re-optimized.

    Parameters
    ----------
    alignment : TrackAlignment
        Previously optimized alignment.
    points : ndarray, shape (N, 2)
        GNSS observations in EOV coordinates.
    max_rms : float
        Maximum acceptable RMS [m].
    max_max_increase : float
        Maximum allowed increase of the largest
        residual relative to the original alignment [m].
    max_rms_increase : float
        Maximum allowed RMS increase relative to
        the original alignment [m].
    max_passes : int
        Maximum number of accepted merges.
    verbose : bool
        Print progress information.
    max_candidates : int
        Maximum number of candidates optimized per pass.
    prefilter_rms_factor : float
        Multiplier applied to the RMS acceptance limit
        during fast candidate screening.
    checkpoint_callback : callable, optional
        Called after every accepted merge with:
        (alignment, merge_number).

    Returns
    -------
    TrackAlignment
        Simplified alignment.
    """

    points = np.asarray(
        points,
        dtype=np.float64,
    )

    if (
        points.ndim != 2
        or points.shape[1] != 2
        or len(points) < 3
        or not np.all(np.isfinite(points))
    ):
        raise ValueError(
            "points must be a finite (N, 2) array."
        )

    if max_candidates < 1:
        raise ValueError(
            "max_candidates must be positive."
        )

    if prefilter_rms_factor < 1.0:
        raise ValueError(
            "prefilter_rms_factor must be >= 1."
        )

    if max_passes < 0:
        raise ValueError(
            "max_passes must be non-negative."
        )

    if (
        max_rms <= 0.0
        or max_max_increase < 0.0
        or max_rms_increase < 0.0
    ):
        raise ValueError(
            "Invalid simplification tolerances."
        )

    # ------------------------------------------
    # Original alignment statistics
    # ------------------------------------------

    original_rms, original_max = (
        _alignment_metrics(
            alignment,
            points,
        )
    )

    rms_limit = min(
        max_rms,
        original_rms + max_rms_increase,
    )

    max_limit = (
        original_max + max_max_increase
    )


    current = alignment

    if verbose:

        print()
        print("Alignment simplification")
        print("------------------------")

        print(
            f"Initial elements: "
            f"{current.element_count}"
        )

        print(
            f"Initial RMS: "
            f"{original_rms * 100:.2f} cm"
        )

        print(
            f"RMS limit: "
            f"{rms_limit * 100:.2f} cm"
        )

        print(
            f"Maximum distance limit: "
            f"{max_limit * 100:.2f} cm"
        )

    # ------------------------------------------
    # Iterative simplification
    # ------------------------------------------

    for iteration in range(max_passes):

        candidates = []

        elements = current.elements

        # --------------------------------------
        # 1. Fast candidate generation
        # --------------------------------------

        for i in range(len(elements) - 1):

            left = elements[i]
            right = elements[i + 1]

            k1 = float(left.curvature)
            k2 = float(right.curvature)

            # Only merge arcs with the same sign
            if k1 == 0.0 or k2 == 0.0:
                continue

            if np.sign(k1) != np.sign(k2):
                continue

            total_length = (
                left.length + right.length
            )

            # Preserve total heading change
            merged_curvature = (
                k1 * left.length
                + k2 * right.length
            ) / total_length

            merged_element = AlignmentElement(
                length=float(total_length),
                curvature=float(merged_curvature),
            )

            new_elements = (
                list(elements[:i])
                + [merged_element]
                + list(elements[i + 2:])
            )

            candidate_alignment = TrackAlignment(
                start_e=current.start_e,
                start_n=current.start_n,
                start_heading=current.start_heading,
                elements=new_elements,
            )

            # ----------------------------------
            # Local geometric screening
            # ----------------------------------

            local_max, local_rms = (
                _local_merge_deviation(
                    left=left,
                    right=right,
                    samples=100,
                )
            )

            if not (
                    np.isfinite(local_max)
                    and np.isfinite(local_rms)
            ):
                continue

            # Rank by local geometric deformation.
            # No hard threshold is applied here.
            candidates.append(
                (
                    local_max,
                    local_rms,
                    i,
                    candidate_alignment,
                )
            )

        if not candidates:

            if verbose:
                print(
                    "No candidates passed "
                    "the fast screening."
                )

            break

        # --------------------------------------
        # 2. Select promising candidates
        # --------------------------------------

        candidates.sort(
            key=lambda item: (
                item[0],
                item[1],
            )
        )

        selected = candidates[:max_candidates]

        if verbose:

            print()
            print("Selected merge candidates")
            print("-------------------------")

            for (
                    local_max,
                    local_rms,
                    index,
                    _,
            ) in selected:
                print(
                    f"Pair {index:2d}-{index + 1:2d}: "
                    f"local max={local_max * 100:.2f} cm, "
                    f"local RMS={local_rms * 100:.2f} cm"
                )

        # --------------------------------------
        # 3. Global optimization
        # --------------------------------------

        accepted = []

        for (
                local_max,
                local_rms,
                index,
                candidate_alignment,
        ) in selected:

            try:

                result = fit_alignment(
                    points=points,
                    initial_alignment=candidate_alignment,
                    min_element_length=5.0,
                    max_curvature=0.05,
                    f_scale=0.05,
                    max_nfev=1500,
                    start_position_sigma=0.10,
                    min_length_factor=0.8,
                    max_length_factor=1.2,
                )

            except (
                ValueError,
                RuntimeError,
                FloatingPointError,
            ) as exc:

                if verbose:
                    print(
                        f"  Pair {index}-{index + 1}: "
                        f"optimization failed: {exc}"
                    )

                continue

            if not result.success:
                continue

            fitted_alignment = result.alignment

            rms, maximum = _alignment_metrics(
                fitted_alignment,
                points,
            )

            if (
                np.isfinite(rms)
                and np.isfinite(maximum)
                and rms <= rms_limit
                and maximum <= max_limit
            ):

                accepted.append(
                    (
                        rms,
                        maximum,
                        index,
                        fitted_alignment,
                    )
                )

        # --------------------------------------
        # 4. Select best accepted merge
        # --------------------------------------

        if not accepted:

            if verbose:
                print(
                    "No acceptable merge "
                    "in the selected candidates."
                )

            break

        best = min(
            accepted,
            key=lambda item: (
                item[0],
                item[1],
            ),
        )

        rms, maximum, index, current = best

        if verbose:

            print(
                f"  Merge {iteration + 1}: "
                f"pair {index}-{index + 1}"
            )

            print(
                f"    Elements: "
                f"{current.element_count}"
            )

            print(
                f"    RMS: "
                f"{rms * 100:.2f} cm"
            )

            print(
                f"    Maximum: "
                f"{maximum * 100:.2f} cm"
            )

        # --------------------------------------
        # 5. Optional checkpoint
        # --------------------------------------

        if checkpoint_callback is not None:

            checkpoint_callback(
                current,
                iteration + 1,
            )

    # ------------------------------------------
    # Final statistics
    # ------------------------------------------

    final_rms, final_max = (
        _alignment_metrics(
            current,
            points,
        )
    )

    if verbose:

        print()
        print("Simplification completed")
        print("------------------------")

        print(
            f"Final elements: "
            f"{current.element_count}"
        )

        print(
            f"Final RMS: "
            f"{final_rms * 100:.2f} cm"
        )

        print(
            f"Final maximum distance: "
            f"{final_max * 100:.2f} cm"
        )

    return current