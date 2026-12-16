from pathlib import Path

import pandas as pd

from src.io.gnss_logger_reader import (
    GnssLoggerReader,
)


DATA_FILE = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "gnss_log_2026_05_29_16_00_11.txt"
)


def main():

    reader = GnssLoggerReader(DATA_FILE)
    data = reader.read()

    fixes = data["Fix"].copy()

    fixes["timestamp"] = pd.to_datetime(
        fixes["UnixTimeMillis"],
        unit="ms",
        utc=True,
    )

    fixes = fixes.sort_values("UnixTimeMillis")

    print("\nGNSS measurement period")
    print("-----------------------")

    print("Start:", fixes["timestamp"].min())
    print("End:  ", fixes["timestamp"].max())

    duration = (
        fixes["timestamp"].max()
        - fixes["timestamp"].min()
    ).total_seconds()

    print(f"Duration: {duration:.1f} s")

    print("\nProviders")
    print("---------")

    print(fixes["Provider"].value_counts(dropna=False))

    print("\nMock locations")
    print("--------------")

    print(fixes["MockLocation"].value_counts(dropna=False))

    print("\nPosition accuracy by provider")
    print("-----------------------------")

    print(
        fixes.groupby("Provider")["AccuracyMeters"]
        .describe()
        .to_string()
    )

    print("\nSampling intervals by provider")
    print("------------------------------")

    for provider, group in fixes.groupby("Provider"):

        dt = (
            group["UnixTimeMillis"]
            .sort_values()
            .diff()
            .dropna()
            / 1000.0
        )

        print(f"\n{provider}")

        print(dt.describe())

    print("\nFirst 20 GNSS positions")
    print("-----------------------")

    columns = [
        "timestamp",
        "Provider",
        "LatitudeDegrees",
        "LongitudeDegrees",
        "AltitudeMeters",
        "AccuracyMeters",
        "SpeedMps",
        "MockLocation",
    ]

    print(
        fixes[columns]
        .head(20)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()