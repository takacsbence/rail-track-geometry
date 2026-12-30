from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.geometry.curvature import (
    CurvatureProfile,
)


@dataclass
class CurvatureSegment:
    """
    Curvature segment representing a straight,
    circular arc or clothoid.
    """

    start_distance: float
    end_distance: float

    segment_type: str

    mean_curvature: float
    std_curvature: float

    point_count: int

    start_curvature: float | None = None
    end_curvature: float | None = None

    @property
    def length(self) -> float:
        return self.end_distance - self.start_distance

    @property
    def radius(self) -> float:
        """
        Estimated unsigned radius.

        For clothoids, returns radius corresponding
        to mean curvature.
        """

        if self.segment_type == "line":
            return np.inf

        if abs(self.mean_curvature) < 1e-12:
            return np.inf

        return 1.0 / abs(self.mean_curvature)

def _linear_segment_cost(
    start: int,
    end: int,
    prefix_sums: tuple[NDArray[np.float64], ...],
) -> tuple[float, float, float]:
    """
    Weighted linear curvature fit for interval [start, end).

    Returns
    -------
    cost : float
        Weighted squared residual sum.
    a : float
        Curvature intercept.
    b : float
        Curvature slope [1/m^2].
    """

    sw, swx, swx2, swk, swxk, swk2 = prefix_sums

    def interval_sum(prefix):
        return prefix[end] - prefix[start]

    W = interval_sum(sw)
    X = interval_sum(swx)
    XX = interval_sum(swx2)
    K = interval_sum(swk)
    XK = interval_sum(swxk)
    KK = interval_sum(swk2)

    if W <= 1.0:
        return np.inf, 0.0, 0.0

    denominator = W * XX - X**2

    if denominator <= 1e-15:
        return np.inf, 0.0, 0.0

    b = (W * XK - X * K) / denominator
    a = (K - b * X) / W

    cost = (
        KK
        - a * K
        - b * XK
    )

    return max(float(cost), 0.0), float(a), float(b)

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

def _build_linear_prefix_sums(
    curvature: NDArray[np.float64],
    weights: NDArray[np.float64],
    step: float,
) -> tuple[NDArray[np.float64], ...]:
    """
    Prefix sums for weighted linear curvature fitting.
    """

    n = len(curvature)

    x = np.arange(n, dtype=np.float64) * step

    valid = (
        np.isfinite(curvature)
        & np.isfinite(weights)
        & (weights > 0.0)
    )

    w = np.where(valid, weights, 0.0)
    k = np.where(valid, curvature, 0.0)

    def prefix(values):
        return np.concatenate(
            ([0.0], np.cumsum(values))
        )

    return (
        prefix(w),
        prefix(w * x),
        prefix(w * x**2),
        prefix(w * k),
        prefix(w * x * k),
        prefix(w * k**2),
    )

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
    clothoid_penalty: float = 0.00001,
) -> list[tuple[int, int, str]]:
    """
    Dynamic programming segmentation with constant
    and linearly varying curvature models.

    Returns
    -------
    list of (start, end, model_type)
        model_type is "constant" or "clothoid".
    """

    n = len(curvature)

    min_samples = max(
        2,
        int(np.ceil(min_segment_length / step)),
    )

    sum_w, sum_wk, sum_wk2 = _build_prefix_sums(
        curvature,
        weights,
    )

    linear_prefix = _build_linear_prefix_sums(
        curvature,
        weights,
        step,
    )

    dp = np.full(n + 1, np.inf)

    previous = np.full(
        n + 1,
        -1,
        dtype=int,
    )

    previous_type = np.full(
        n + 1,
        "",
        dtype=object,
    )

    dp[0] = -penalty

    for end in range(min_samples, n + 1):

        best_cost = np.inf
        best_start = -1
        best_type = ""

        for start in range(
            0,
            end - min_samples + 1,
        ):

            if not np.isfinite(dp[start]):
                continue

            constant_cost = _segment_cost(
                start,
                end,
                sum_w,
                sum_wk,
                sum_wk2,
            )

            linear_cost, _, _ = _linear_segment_cost(
                start,
                end,
                linear_prefix,
            )

            if linear_cost + clothoid_penalty < constant_cost:

                segment_cost = (
                    linear_cost
                    + clothoid_penalty
                )

                model_type = "clothoid"

            else:

                segment_cost = constant_cost
                model_type = "constant"

            total_cost = (
                dp[start]
                + segment_cost
                + penalty
            )

            if total_cost < best_cost:

                best_cost = total_cost
                best_start = start
                best_type = model_type

        dp[end] = best_cost
        previous[end] = best_start
        previous_type[end] = best_type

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

        intervals.append(
            (
                start,
                end,
                previous_type[end],
            )
        )

        end = start

    intervals.reverse()

    return intervals


def segment_curvature(
    profile: CurvatureProfile,
    straight_threshold: float = 0.0005,
    min_segment_length: float = 40.0,
    penalty: float = 0.00005,
    max_gap_length: float = 30.0,
    clothoid_penalty: float = 0.00001,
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

        linear_prefix = _build_linear_prefix_sums(
            block_curvature,
            block_weights,
            step,
        )

        for local_start, local_end, model_type in intervals:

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

            start_distance = float(
                s[start] - step / 2.0
            )

            end_distance = float(
                s[end - 1] + step / 2.0
            )

            start_curvature = None
            end_curvature = None

            if model_type == "clothoid":

                _, a, b = _linear_segment_cost(
                    local_start,
                    local_end,
                    linear_prefix,
                )

                # Local coordinates within the block
                x_start = (
                                  local_start - 0.5
                          ) * step

                x_end = (
                                local_end - 0.5
                        ) * step

                start_curvature = (
                        a + b * x_start
                )

                end_curvature = (
                        a + b * x_end
                )

                segment_type = "clothoid"

            elif abs(mean_curvature) <= straight_threshold:

                segment_type = "line"
                mean_curvature = 0.0

            elif mean_curvature > 0.0:

                segment_type = "left_arc"

            else:

                segment_type = "right_arc"

            segments.append(
                CurvatureSegment(
                    start_distance=start_distance,
                    end_distance=end_distance,
                    segment_type=segment_type,
                    mean_curvature=mean_curvature,
                    std_curvature=std_curvature,
                    point_count=int(np.sum(mask)),
                    start_curvature=start_curvature,
                    end_curvature=end_curvature,
                )
            )

    return segments