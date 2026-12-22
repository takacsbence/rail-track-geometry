import numpy as np

from pathlib import Path

from src.io.gnss_logger_reader import GnssLoggerReader
from src.processing.imu_synchronization import (
    synchronize_gyro_gnss,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "gnss_log_2026_05_29_16_00_11.txt"
)


def main():

    reader = GnssLoggerReader(DATA_FILE)
    data = reader.read()

    synchronized = synchronize_gyro_gnss(
        gyro=data["UncalGyro"],
        fixes=data["Fix"],
    )

    print()
    print("IMU synchronization")
    print("-------------------")

    print(
        f"Synchronized observations: "
        f"{len(synchronized)}"
    )

    t = synchronized[
        "elapsedRealtimeNanos"
    ].to_numpy(dtype=np.float64)

    dt = np.diff(t) * 1e-9

    print(
        f"Median sampling interval: "
        f"{np.median(dt) * 1000:.2f} ms"
    )

    print(
        f"Median sampling frequency: "
        f"{1.0 / np.median(dt):.2f} Hz"
    )

    print()
    print("Speed statistics")
    print("----------------")

    print(
        synchronized["SpeedMps"].describe()
    )

    print()
    print("Corrected gyroscope statistics")
    print("------------------------------")

    print(
        synchronized[
            [
                "GyroXRadPerSec",
                "GyroYRadPerSec",
                "GyroZRadPerSec",
            ]
        ].describe()
    )


if __name__ == "__main__":
    main()