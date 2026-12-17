# Rail Track Geometry

Reconstructing railway horizontal alignment geometry from RTK GNSS trajectories, with a future extension to smartphone inertial measurements.

The project processes an Android **GNSS Logger** recording made on a narrow-gauge railway vehicle. A separate u-blox RTK GNSS receiver supplied positions to Android through mock locations, while the phone recorded accelerometer, gyroscope and orientation measurements. The current workflow uses the GNSS positions to estimate a sequence of straight lines and circular arcs with **G1 continuity** (continuous position and tangent direction).

> **Status:** Research prototype. A selected 515 m test section has been fitted successfully; automatic, reliable reconstruction of the entire route is not yet implemented.

## Current workflow

1. **Read the Android GNSS Logger file.** Parse record types such as `Fix`, `Raw`, `UncalAccel`, `UncalGyro`, `OrientationDeg` and `GameRotationVector`.
2. **Build a GNSS trajectory.** Select mock-location fixes, filter by reported horizontal accuracy, remove duplicates and split the observations at large time or spatial gaps.
3. **Transform coordinates.** Convert ETRS89 geographic 3D coordinates (`EPSG:4937`) to Hungarian EOV with EOMA 1980 height (`EPSG:10660`) using PROJ/pyproj and the appropriate grid files.
4. **Estimate local curvature.** Apply moving-window, PCA-based quadratic polynomial fitting to the projected GNSS trajectory.
5. **Generate initial segments.** Approximate the curvature profile by piecewise constant curvature using dynamic programming with a segment-count penalty.
6. **Fit independent geometric elements.** Refine the initial line/arc candidates with adaptive fitting against the original GNSS coordinates.
7. **Construct a continuous alignment.** Build a `TrackAlignment` from the fitted candidates, clipping to a selected chainage range and provisionally filling uncovered intervals.
8. **Optimize against GNSS observations.** Adjust the alignment start state, element lengths and arc curvatures with robust nonlinear least squares, using nearest-point projections onto the finite alignment.

The fitted `TrackAlignment` represents elements by length and signed curvature: `0` for a line, positive for a left-hand arc and negative for a right-hand arc. Sequential propagation enforces G1 continuity. Curvature continuity (G2) is **not** currently enforced; transition curves are not yet modeled.

## Example result

For a selected section of the recorded route (trajectory segment 0, approximate input chainage **6697.5–7212.5 m**, 55 GNSS points):

| Metric | Result |
| --- | ---: |
| Initial orthogonal-distance RMS | 69.76 cm |
| Final orthogonal-distance RMS | **2.72 cm** |
| Median distance | 1.38 cm |
| 95th percentile distance | 5.57 cm |
| Maximum distance | 9.08 cm |
| Non-monotonic projected chainages | 0 |

Fitted geometry:

| Element | Length | Curvature | Radius |
| --- | ---: | ---: | ---: |
| Straight | 328.932 m | 0 | Infinite |
| Right-hand circular arc | 159.385 m | -0.0049916 1/m | 200.34 m |
| Straight | 40.000 m | 0 | Infinite |

These are **results for one test section**, not a validated accuracy claim for the full railway. The last element's length is weakly constrained by nearest-point fitting without an explicit end-condition.

## Repository layout

The current project uses `src` imports (for example, `from src.models.alignment import TrackAlignment`). Important modules and scripts include:

```text
rail-track-geometry/
├── README.md
├── pyproject.toml
├── data/
│   ├── raw/                 # local GNSS Logger recordings (not committed)
│   └── results/             # generated figures (not committed)
├── src/
│   ├── io/
│   │   └── gnss_logger_reader.py
│   ├── models/
│   │   ├── trajectory.py
│   │   └── alignment.py
│   ├── geometry/
│   │   ├── line.py
│   │   ├── circular_arc.py
│   │   └── curvature.py
│   ├── processing/
│   │   ├── trajectory_builder.py
│   │   └── curvature_segmentation.py
│   └── fitting/
│       ├── adaptive_fit.py
│       ├── initial_alignment.py
│       └── alignment_fit.py
└── scripts/
    ├── test_gnss_logger.py
    ├── analyze_gnss_fixes.py
    ├── plot_gnss_trajectory.py
    ├── test_curvature.py
    ├── test_curvature_windows.py
    ├── test_curvature_segmentation.py
    └── test_alignment_fit.py
```

## Setup

Requirements: **Python 3.11+** and a working PROJ installation with the transformation grids needed for the selected coordinate operation.

From the repository root in a Windows PowerShell terminal:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
```

The project uses NumPy, pandas, matplotlib, SciPy and pyproj. Ensure these are declared as dependencies in `pyproject.toml`; if SciPy or pyproj is missing, install them in the **project virtual environment**, not the global Python installation:

```powershell
.\.venv\Scripts\python.exe -m pip install scipy pyproj
```

### Coordinate transformation grids

The accurate `EPSG:4937` → `EPSG:10660` operation requires the PROJ grid files `hu_bme_hd72corr.tif` and `hu_bme_geoid2014.tif`. If they are missing, install them into the active pyproj environment:

```powershell
.\.venv\Scripts\python.exe -m pyproj sync --file hu_bme_hd72corr.tif
.\.venv\Scripts\python.exe -m pyproj sync --file hu_bme_geoid2014.tif
```

Check the selected operation and its availability with `pyproj.transformer.TransformerGroup`. Do not silently fall back to a ballpark transformation when evaluating centimetre-level GNSS data. The source height must be ellipsoidal for the intended 3D transformation; verify how the mock-location application populates Android's altitude field.

## Running the example

1. Place your GNSS Logger text file in `data/raw/`.
2. Update `DATA_FILE` in the desired script to match its filename.
3. Run, for example:

```powershell
.\.venv\Scripts\python.exe scripts\test_alignment_fit.py
```

The alignment-fitting test currently selects `SEGMENT_ID = 0`, `START_S = 6697.5` and `END_S = 7212.5` m. It generates the curvature profile, initial segmentation and adaptive geometric candidates, then builds and optimizes the continuous alignment for that selected interval. Generated plots are written to `data/results/`.

Other useful entry points:

```powershell
.\.venv\Scripts\python.exe scripts\analyze_gnss_fixes.py
.\.venv\Scripts\python.exe scripts\plot_gnss_trajectory.py
.\.venv\Scripts\python.exe scripts\test_curvature_windows.py
.\.venv\Scripts\python.exe scripts\test_curvature_segmentation.py
```

## Data quality and limitations

- The Android `SolutionType` field was empty in the examined log. `MockLocation=1` and a small `AccuracyMeters` value indicate the likely external GNSS source, **not independently verified RTK FIX status**.
- The working trajectory filter uses a reported accuracy threshold of **0.20 m**. These reported values should not automatically be interpreted as statistical standard deviations.
- The measurement contains GNSS gaps. Missing curvature estimates and missing GNSS observations are different issues; provisional elements inserted into gaps are **not observed track geometry**.
- A small local-curvature estimate does not guarantee that a long section is straight. The independent/adaptive GNSS fit and global residuals must be checked.
- Nearest-point fitting can leave the final element length poorly determined; endpoint constraints and stable chainage assignment remain areas for improvement.
- The antenna-to-track-centerline offset, vehicle attitude, and any cant/roll effects must be accounted for before interpreting the result as the physical track axis at centimetre accuracy.
- The full route is not yet globally fitted, and self-nearby track sections may require monotonic chainage constraints.

## Planned development

- Endpoint constraints and stronger treatment of element boundaries.
- Automatic fitting of longer sections using overlapping windows, followed by consistent joining.
- Model selection and merging of unnecessary geometric elements.
- Transition-curve (e.g., clothoid) support and curvature continuity where appropriate.
- GNSS/IMU time synchronization and estimation of curvature from gyro yaw rate (`κ = yaw_rate / speed`) and corrected lateral acceleration (`κ = lateral_acceleration / speed²`).
- Independent validation against surveyed control or reference track geometry.

## Data and reproducibility

Keep raw GNSS/IMU recordings and generated outputs out of Git. Suggested `.gitignore` entries:

```gitignore
/data/raw/
/data/processed/
/data/results/
.venv/
__pycache__/
*.py[cod]
```

Record the input filename, filter thresholds, PROJ operation, software versions and optimization settings when comparing experiments. The example statistics above are from a development run and are provided as a reproducibility target, not as a packaged dataset.
