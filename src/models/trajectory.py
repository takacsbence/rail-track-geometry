from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass
class Trajectory:
    """
    GNSS trajectory in a projected metric coordinate system.

    Coordinates are stored as NumPy arrays.
    All arrays must have the same length.
    """

    timestamp: NDArray[np.datetime64]

    e: NDArray[np.float64]
    n: NDArray[np.float64]
    h: NDArray[np.float64]

    accuracy: NDArray[np.float64]
    speed: NDArray[np.float64]

    segment_id: NDArray[np.int32]

    distance: NDArray[np.float64] = field(init=False)

    alignment_chainage: NDArray[np.float64] | None = field(
        default=None,
        init=False,
    )

    def __post_init__(self):

        self.timestamp = np.asarray(
            self.timestamp,
            dtype="datetime64[ns]",
        )

        self.e = np.asarray(self.e, dtype=np.float64)
        self.n = np.asarray(self.n, dtype=np.float64)
        self.h = np.asarray(self.h, dtype=np.float64)

        self.accuracy = np.asarray(
            self.accuracy,
            dtype=np.float64,
        )

        self.speed = np.asarray(
            self.speed,
            dtype=np.float64,
        )

        self.segment_id = np.asarray(
            self.segment_id,
            dtype=np.int32,
        )

        self._validate()

        self.distance = self._compute_distance()

    def _validate(self):
        """
        Validate trajectory arrays.
        """

        size = len(self.e)

        arrays = [
            self.timestamp,
            self.n,
            self.h,
            self.accuracy,
            self.speed,
            self.segment_id,
        ]

        if any(len(array) != size for array in arrays):
            raise ValueError(
                "All trajectory arrays must have the same length."
            )

        if size == 0:
            raise ValueError("Trajectory cannot be empty.")

        if not np.all(np.isfinite(self.e)):
            raise ValueError("Invalid easting coordinates.")

        if not np.all(np.isfinite(self.n)):
            raise ValueError("Invalid northing coordinates.")

        if np.any(np.diff(self.timestamp) < np.timedelta64(0, "ns")):
            raise ValueError("Trajectory timestamps must be sorted.")

        if np.any(self.segment_id < 0):
            raise ValueError("Segment IDs must be non-negative.")

        if np.any(np.diff(self.segment_id) < 0):
            raise ValueError("Segment IDs must be ordered.")

    def _compute_distance(self) -> NDArray[np.float64]:
        """
        Compute cumulative horizontal distance.

        Distances across segment boundaries are excluded.
        """

        de = np.diff(self.e)
        dn = np.diff(self.n)

        step = np.hypot(de, dn)

        same_segment = (
            self.segment_id[1:]
            == self.segment_id[:-1]
        )

        step[~same_segment] = 0.0

        return np.concatenate(
            ([0.0], np.cumsum(step))
        )

    def assign_alignment_chainage(
        self,
        alignment,
    ) -> None:
        """
        Assign projected alignment chainages to GNSS observations.

        The original cumulative GNSS distance is preserved.
        """

        projection = alignment.project_points(
            self.coordinates
        )

        self.alignment_chainage = (
            projection.chainages.copy()
        )

    @property
    def size(self) -> int:
        """Number of trajectory observations."""

        return len(self.e)

    @property
    def length(self) -> float:
        """Total observed horizontal trajectory length."""

        return float(self.distance[-1])

    @property
    def segment_count(self) -> int:
        """Number of trajectory segments."""

        return len(np.unique(self.segment_id))

    @property
    def coordinates(self) -> NDArray[np.float64]:
        """
        Return horizontal coordinates as an (N, 2) array.
        """

        return np.column_stack((self.e, self.n))

    def get_segment(self, segment_id: int):

        mask = self.segment_id == segment_id

        result = Trajectory(
            timestamp=self.timestamp[mask],
            e=self.e[mask],
            n=self.n[mask],
            h=self.h[mask],
            accuracy=self.accuracy[mask],
            speed=self.speed[mask],
            segment_id=self.segment_id[mask],
        )

        if self.alignment_chainage is not None:
            result.alignment_chainage = (
                self.alignment_chainage[mask].copy()
            )
        result.distance = self.distance[mask].copy()

        return result