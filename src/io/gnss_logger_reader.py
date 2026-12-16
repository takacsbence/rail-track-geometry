from pathlib import Path
from collections import defaultdict
import csv

import pandas as pd


class GnssLoggerReader:
    """
    Reader for Android GNSS Logger text files.

    The file contains multiple record types with different
    column definitions.
    """

    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)

        self.headers = {}
        self.records = defaultdict(list)

    def read(self) -> dict[str, pd.DataFrame]:
        """
        Read the GNSS Logger file.

        Returns
        -------
        dict[str, pd.DataFrame]
            DataFrames indexed by record type.
        """

        with self.file_path.open(
            "r",
            encoding="utf-8-sig",
            errors="replace",
            newline="",
        ) as file:

            reader = csv.reader(file)

            for row in reader:

                if not row:
                    continue

                record_type = row[0].strip()

                if not record_type:
                    continue

                # Header definitions may be prefixed with '#'.
                if record_type.startswith("#"):

                    record_type = record_type.lstrip("#").strip()

                    if len(row) > 1:
                        self.headers[record_type] = [
                            column.strip()
                            for column in row[1:]
                        ]

                    continue

                # Ignore metadata and unknown record types.
                if record_type not in self.headers:
                    continue

                columns = self.headers[record_type]
                values = row[1:]

                if len(values) < len(columns):
                    values += [""] * (len(columns) - len(values))

                if len(values) > len(columns):
                    continue

                self.records[record_type].append(values)

        result = {}

        for record_type, rows in self.records.items():

            columns = self.headers[record_type]

            df = pd.DataFrame(
                rows,
                columns=columns,
            )

            for column in df.columns:

                if column in ("Provider", "SolutionType", "Data(Bytes)"):
                    continue

                df[column] = pd.to_numeric(
                    df[column],
                    errors="coerce",
                )

            result[record_type] = df

        return result