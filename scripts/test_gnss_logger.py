from pathlib import Path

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

    print("Loaded GNSS Logger records")
    print("--------------------------")

    for record_type, df in data.items():

        print(
            f"{record_type:25s}: "
            f"{len(df):8d} records"
        )

    if "Fix" in data:

        fixes = data["Fix"]

        print()
        print("GNSS fixes")
        print("----------")

        print(fixes.head())

        print()
        print("Solution types:")

        if "SolutionType" in fixes.columns:

            print(
                fixes["SolutionType"].value_counts(
                    dropna=False
                )
            )

    for name in (
            "UncalGyro",
            "UncalAccel",
            "GameRotationVector",
            "OrientationDeg",
            "Fix",
    ):
        df = data[name]

        print()
        print(name)
        print("-" * len(name))

        print("Columns:")
        print(list(df.columns))

        print()
        print("First 3 records:")
        print(df.head(3).to_string(index=False))

if __name__ == "__main__":
    main()