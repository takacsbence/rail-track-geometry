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

    doc.layers.new(
        "TRACK_LINES",
        dxfattribs={"color": 7},
    )

    doc.layers.new(
        "TRACK_ARCS",
        dxfattribs={"color": 4},
    )

    doc.layers.new(
        "TRACK_CLOTHOIDS",
        dxfattribs={"color": 6},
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
    # Preserve vertices at geometric boundaries.

    alignment_points = []

    boundaries = alignment.chainages

    layer_map = {
        "line": "TRACK_LINES",
        "arc": "TRACK_ARCS",
        "clothoid": "TRACK_CLOTHOIDS",
    }

    for i, element in enumerate(alignment.elements):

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

        element_points = [
            alignment.position(float(s))
            for s in chainages
        ]

        # Export individual geometric element
        layer = layer_map[element.element_type]

        msp.add_lwpolyline(
            element_points,
            dxfattribs={
                "layer": layer,
            },
        )

        # Build complete continuous alignment
        if i > 0:
            element_points = element_points[1:]

        alignment_points.extend(element_points)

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