from pathlib import Path

import numpy as np
import ezdxf

from numpy.typing import NDArray

from src.models.alignment import TrackAlignment


def write_alignment_dxf(
    file_path: str | Path,
    points: NDArray[np.float64],
    alignment: TrackAlignment,
    sampling_step: float = 0.5,
) -> None:
    """
    Export measured GNSS points and a fitted horizontal
    track alignment to a DXF file.

    Parameters
    ----------
    file_path : str or Path
        Output DXF file path.
    points : ndarray, shape (N, 2)
        Measured EOV coordinates [m].
    alignment : TrackAlignment
        Fitted G1-continuous horizontal alignment.
    sampling_step : float
        Maximum sampling interval along the alignment [m].
    """

    file_path = Path(file_path)

    points = np.asarray(
        points,
        dtype=np.float64,
    )

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Points must have shape (N, 2).")

    if not np.all(np.isfinite(points)):
        raise ValueError("Point coordinates must be finite.")

    if not np.isfinite(sampling_step) or sampling_step <= 0:
        raise ValueError("sampling_step must be positive.")

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 6  # Meters

    msp = doc.modelspace()

    # Define CAD layers
    doc.layers.new(
        "GNSS_POINTS",
        dxfattribs={"color": 1},
    )

    doc.layers.new(
        "TRACK_ALIGNMENT",
        dxfattribs={"color": 3},
    )

    doc.layers.new(
        "ELEMENT_BOUNDARIES",
        dxfattribs={"color": 5},
    )

    # Export measured GNSS points
    for e, n in points:
        msp.add_point(
            (float(e), float(n)),
            dxfattribs={
                "layer": "GNSS_POINTS",
            },
        )

    # Sample each alignment element separately.
    # This guarantees vertices at geometric boundaries.
    alignment_points = []

    boundaries = alignment.chainages

    for i in range(alignment.element_count):

        start_s = boundaries[i]
        end_s = boundaries[i + 1]

        length = end_s - start_s

        sample_count = max(
            1,
            int(np.ceil(length / sampling_step)),
        )

        chainages = np.linspace(
            start_s,
            end_s,
            sample_count + 1,
        )

        # Avoid duplicate vertices at element boundaries
        if i > 0:
            chainages = chainages[1:]

        for s in chainages:
            alignment_points.append(
                alignment.position(float(s))
            )

    # Export fitted alignment
    msp.add_lwpolyline(
        alignment_points,
        dxfattribs={
            "layer": "TRACK_ALIGNMENT",
        },
    )

    # Export geometric element boundaries
    for s in boundaries:

        e, n = alignment.position(float(s))

        msp.add_circle(
            center=(float(e), float(n)),
            radius=0.5,
            dxfattribs={
                "layer": "ELEMENT_BOUNDARIES",
            },
        )

    doc.saveas(file_path)