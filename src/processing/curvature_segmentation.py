from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.geometry.curvature import (
    CurvatureProfile,
)


@dataclass
class CurvatureSegment:
    """
    Piecewise constant curvature segment.

    Distances are measured along the input trajectory.
    """

    start_distance: float
    end_distance: float

    segment_type: str

    mean_curvature: float
    std_curvature: float

    point_count: int

    @property
    def length(self) -> float:
        """Segment length in meters."""
        return self.end_distance - self.start_distance

    @property
    def radius(self) -> float:
        """Estimated unsigned radius in meters."""

        if self.segment_type == "line":
            return np.inf

        if abs(self.mean_curvature) < 1e-12:
            return np.inf

        return 1.0 / abs(self.mean_curvature)


def _segment_cost(
    start: int,
    end: int,
    sum_w: NDArray[np.float64],
    sum_wk: NDArray[np.float64],
    sum_wk2: NDArray[np.float64],
) -> float:
    """
    Calculate weighted squared error for interval [start, end).

    Prefix sums allow constant-time cost evaluation.
    """

    w = sum_w[end] - sum_w[start]

    if w <= 0.0:
        return np.inf

    wk = sum_wk[end] - sum_wk[start]
    wk2 = sum_wk2[end] - sum_wk2[start]

    cost = wk2 - wk**2 / w

    return max(float(cost), 0.0)


def _build_prefix_sums(
    curvature: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """
    Build prefix sums for weighted curvature fitting.
    """

    valid = (
        np.isfinite(curvature)
        & np.isfinite(weights)
        & (weights > 0.0)
    )

    w = np.where(valid, weights, 0.0)
    k = np.where(valid, curvature, 0.0)

    sum_w = np.concatenate(
        ([0.0], np.cumsum(w))
    )

    sum_wk = np.concatenate(
        ([0.0], np.cumsum(w * k))
    )

    sum_wk2 = np.concatenate(
        ([0.0], np.cumsum(w * k**2))
    )

    return sum_w, sum_wk, sum_wk2


def _find_blocks(
    valid: NDArray[np.bool_],
    step: float,
    max_gap_length: float,
) -> list[tuple[int, int]]:
    """
    Split the profile at long runs of invalid observations.

    Short invalid runs remain inside the optimization blocks.
    """

    n = len(valid)

    if n == 0:
        return []

    invalid = ~valid

    changes = np.flatnonzero(
        invalid[1:] != invalid[:-1]
    ) + 1

    boundaries = np.concatenate(
        ([0], changes, [n])
    )

    breaks = [0]

    for start, end in zip(
        boundaries[:-1],
        boundaries[1:],
    ):

        if not invalid[start]:
            continue

        gap_length = (end - start) * step

        if gap_length > max_gap_length:

            breaks.extend([int(start), int(end)])

    breaks.append(n)

    breaks = sorted(set(breaks))

    blocks = []

    for start, end in zip(
        breaks[:-1],
        breaks[1:],
    ):

        if np.any(valid[start:end]):
            blocks.append((start, end))

    return blocks


def _optimize_block(
    curvature: NDArray[np.float64],
    weights: NDArray[np.float64],
    step: float,
    min_segment_length: float,
    penalty: float,
) -> list[tuple[int, int]]:
    """
    Find optimal piecewise constant segmentation using
    dynamic programming.

    Returns intervals with exclusive end indices.
    """

    n = len(curvature)

    min_samples = max(
        1,
        int(np.ceil(min_segment_length / step)),
    )

    sum_w, sum_wk, sum_wk2 = _build_prefix_sums(
        curvature,
        weights,
    )

    dp = np.full(n + 1, np.inf)
    previous = np.full(n + 1, -1, dtype=int)

    dp[0] = -penalty

    for end in range(min_samples, n + 1):

        best_cost = np.inf
        best_start = -1

        for start in range(
            0,
            end - min_samples + 1,
        ):

            if not np.isfinite(dp[start]):
                continue

            cost = _segment_cost(
                start,
                end,
                sum_w,
                sum_wk,
                sum_wk2,
            )

            if not np.isfinite(cost):
                continue

            total_cost = (
                dp[start]
                + cost
                + penalty
            )

            if total_cost < best_cost:
                best_cost = total_cost
                best_start = start

        dp[end] = best_cost
        previous[end] = best_start

    if previous[n] < 0:
        return []

    intervals = []

    end = n

    while end > 0:

        start = previous[end]

        if start < 0:
            raise RuntimeError(
                "Invalid segmentation backtracking."
            )

        intervals.append((start, end))
        end = start

    intervals.reverse()

    return intervals


def segment_curvature(
    profile: CurvatureProfile,
    straight_threshold: float = 0.0005,
    min_segment_length: float = 40.0,
    penalty: float = 0.00005,
    max_gap_length: float = 30.0,
) -> list[CurvatureSegment]:
    """
    Segment a curvature profile into piecewise constant regions.

    Parameters
    ----------
    profile : CurvatureProfile
        Input curvature profile.
    straight_threshold : float
        Absolute curvature threshold for straight segments [1/m].
    min_segment_length : float
        Minimum segment length [m].
    penalty : float
        Penalty for introducing an additional segment.
        Units are 1/m^2 when unit weights are used.
    max_gap_length : float
        Maximum invalid-data gap allowed inside a block [m].

    Returns
    -------
    list[CurvatureSegment]
        Initial geometric segments.
    """

    s = np.asarray(
        profile.distance,
        dtype=np.float64,
    )

    kappa = np.asarray(
        profile.curvature,
        dtype=np.float64,
    )

    if len(s) < 2:
        return []

    if np.any(np.diff(s) <= 0):
        raise ValueError(
            "Curvature distances must be strictly increasing."
        )

    step = float(np.median(np.diff(s)))

    if not np.allclose(
        np.diff(s),
        step,
        rtol=1e-4,
        atol=1e-6,
    ):
        raise ValueError(
            "Curvature profile must have uniform spacing."
        )

    valid = np.isfinite(kappa)

    # Unit weights for the initial implementation.
    weights = np.where(valid, 1.0, 0.0)

    blocks = _find_blocks(
        valid=valid,
        step=step,
        max_gap_length=max_gap_length,
    )

    segments = []

    for block_start, block_end in blocks:

        block_curvature = kappa[
            block_start:block_end
        ]

        block_weights = weights[
            block_start:block_end
        ]

        intervals = _optimize_block(
            curvature=block_curvature,
            weights=block_weights,
            step=step,
            min_segment_length=min_segment_length,
            penalty=penalty,
        )

        for local_start, local_end in intervals:

            start = block_start + local_start
            end = block_start + local_end

            values = kappa[start:end]
            mask = np.isfinite(values)

            if not np.any(mask):
                continue

            mean_curvature = float(
                np.mean(values[mask])
            )

            std_curvature = float(
                np.std(values[mask])
            )

            if abs(mean_curvature) <= straight_threshold:

                segment_type = "line"
                mean_curvature = 0.0

            elif mean_curvature > 0:

                segment_type = "left_arc"

            else:

                segment_type = "right_arc"

            start_distance = float(
                s[start] - step / 2.0
            )

            end_distance = float(
                s[end - 1] + step / 2.0
            )

            segments.append(
                CurvatureSegment(
                    start_distance=start_distance,
                    end_distance=end_distance,
                    segment_type=segment_type,
                    mean_curvature=mean_curvature,
                    std_curvature=std_curvature,
                    point_count=int(np.sum(mask)),
                )
            )

    return segments