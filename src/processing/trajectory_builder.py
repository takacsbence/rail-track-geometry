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
        max_accuracy: float = 0.05,
        max_time_gap: float = 5.0,
        max_distance_gap: float = 30.0,
    ):

        self.max_accuracy = max_accuracy
        self.max_time_gap = max_time_gap
        self.max_distance_gap = max_distance_gap

        self.transformer = Transformer.from_crs(
            "EPSG:4937",
            "EPSG:10660",
            always_xy=True,
            allow_ballpark=False,
            only_best=True,
        )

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
            raise ValueError("No valid GNSS observations found.")

        # Convert timestamps
        timestamp = pd.to_datetime(
            df["UnixTimeMillis"],
            unit="ms",
            utc=True,
        ).to_numpy(dtype="datetime64[ns]")

        # Coordinate transformation
        e, n, h = self.transformer.transform(
            df["LongitudeDegrees"].to_numpy(),
            df["LatitudeDegrees"].to_numpy(),
            df["AltitudeMeters"].to_numpy(),
        )

        # Calculate time differences
        dt = np.diff(
            df["UnixTimeMillis"].to_numpy()
        ) / 1000.0

        # Calculate horizontal distances
        step = np.hypot(
            np.diff(e),
            np.diff(n),
        )

        # Identify segment boundaries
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

        return Trajectory(
            timestamp=timestamp,
            e=e,
            n=n,
            h=h,
            accuracy=df["AccuracyMeters"].to_numpy(),
            speed=df["SpeedMps"].to_numpy(),
            segment_id=segment_id,
        )