import numpy as np
import pandas as pd

from pyproj import Transformer

from src.models.trajectory import Trajectory


class TrajectoryBuilder:
    """
    Build a projected GNSS trajectory from Android GNSS fixes.
    """

    def __init__(
        self,
        max_accuracy: float = 0.20,
        max_time_gap: float = 5.0,
        max_distance_gap: float = 30.0,
        stationary_speed_threshold: float = 0.2,
        stationary_radius: float = 0.10,
        remove_stationary_points: bool = True,
    ):

        self.max_accuracy = max_accuracy
        self.max_time_gap = max_time_gap
        self.max_distance_gap = max_distance_gap

        self.stationary_speed_threshold = stationary_speed_threshold
        self.stationary_radius = stationary_radius
        self.remove_stationary_points = remove_stationary_points

        self.transformer = Transformer.from_crs(
            "EPSG:4937",
            "EPSG:10660",
            always_xy=True,
            allow_ballpark=False,
            only_best=True,
        )

    @staticmethod
    def filter_stationary_points(
        df: pd.DataFrame,
        e: np.ndarray,
        n: np.ndarray,
        segment_id: np.ndarray,
        speed_threshold: float = 0.2,
        radius: float = 0.10,
    ) -> np.ndarray:
        """
        Identify redundant stationary GNSS observations.

        Consecutive low-speed observations within a small
        spatial radius are treated as stationary groups.

        The first and last observations of each group
        are retained.

        Stationary groups cannot cross segment boundaries.

        Returns
        -------
        np.ndarray
            Boolean mask indicating observations to retain.
        """

        speed = df["SpeedMps"].to_numpy(dtype=np.float64)

        e = np.asarray(e, dtype=np.float64)
        n = np.asarray(n, dtype=np.float64)
        segment_id = np.asarray(segment_id)

        size = len(df)

        if not (
            len(e) == len(n) == len(segment_id) == size
        ):
            raise ValueError(
                "All input arrays must have equal length."
            )

        keep = np.ones(size, dtype=bool)

        i = 0

        while i < size:

            if (
                not np.isfinite(speed[i])
                or speed[i] >= speed_threshold
            ):
                i += 1
                continue

            start = i
            j = i + 1

            while j < size:

                # Do not cross measurement segment boundaries
                if segment_id[j] != segment_id[start]:
                    break

                if (
                    not np.isfinite(speed[j])
                    or speed[j] >= speed_threshold
                ):
                    break

                distance = np.hypot(
                    e[j] - e[start],
                    n[j] - n[start],
                )

                if distance > radius:
                    break

                j += 1

            # Preserve first and last observation
            if j - start > 2:
                keep[start + 1:j - 1] = False

            i = j

        return keep

    def build(self, fixes: pd.DataFrame) -> Trajectory:
        """
        Build a trajectory from GNSS Logger Fix records.
        """

        df = fixes.copy()

        # Select external GNSS observations
        df = df[
            (df["MockLocation"] == 1)
            & (df["AccuracyMeters"] <= self.max_accuracy)
        ].copy()

        # Prefer GPS over FLP for duplicate observations
        df["provider_priority"] = (
            df["Provider"]
            .map({"GPS": 0, "FLP": 1})
            .fillna(2)
        )

        df = df.sort_values(
            ["UnixTimeMillis", "provider_priority"]
        )

        df = df.drop_duplicates(
            subset=[
                "UnixTimeMillis",
                "LatitudeDegrees",
                "LongitudeDegrees",
            ],
            keep="first",
        )

        if df.empty:
            raise ValueError(
                "No valid GNSS observations found."
            )

        # Coordinate transformation: ETRS89 -> EOV
        e, n, h = self.transformer.transform(
            df["LongitudeDegrees"].to_numpy(),
            df["LatitudeDegrees"].to_numpy(),
            df["AltitudeMeters"].to_numpy(),
        )

        e = np.asarray(e, dtype=np.float64)
        n = np.asarray(n, dtype=np.float64)
        h = np.asarray(h, dtype=np.float64)

        # Calculate original time intervals
        dt = np.diff(
            df["UnixTimeMillis"].to_numpy(dtype=np.float64)
        ) / 1000.0

        # Calculate original horizontal point spacing
        step = np.hypot(
            np.diff(e),
            np.diff(n),
        )

        # Identify segment boundaries before stationary filtering
        new_segment = (
            (dt > self.max_time_gap)
            | (step > self.max_distance_gap)
        )

        segment_id = np.concatenate(
            (
                [0],
                np.cumsum(new_segment),
            )
        ).astype(np.int32)

        # Filter redundant stationary observations
        if self.remove_stationary_points:

            keep = self.filter_stationary_points(
                df=df,
                e=e,
                n=n,
                segment_id=segment_id,
                speed_threshold=self.stationary_speed_threshold,
                radius=self.stationary_radius,
            )

            removed_count = int(np.sum(~keep))

            print(
                f"Stationary GNSS observations removed: "
                f"{removed_count}"
            )

            # Apply the same mask to every observation array
            df = df.iloc[keep].copy()

            e = e[keep]
            n = n[keep]
            h = h[keep]

            segment_id = segment_id[keep]

        # Reindex segment identifiers if necessary
        unique_ids = np.unique(segment_id)

        segment_id = np.searchsorted(
            unique_ids,
            segment_id,
        ).astype(np.int32)

        # Convert timestamps after filtering
        timestamp = pd.to_datetime(
            df["UnixTimeMillis"],
            unit="ms",
            utc=True,
        ).to_numpy(dtype="datetime64[ns]")

        return Trajectory(
            timestamp=timestamp,
            e=e,
            n=n,
            h=h,
            accuracy=df["AccuracyMeters"].to_numpy(
                dtype=np.float64
            ),
            speed=df["SpeedMps"].to_numpy(
                dtype=np.float64
            ),
            segment_id=segment_id,
        )