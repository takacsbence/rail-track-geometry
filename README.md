# Rail Track Geometry

Reconstructing railway horizontal alignment geometry from RTK GNSS trajectories, with experimental integration of smartphone inertial measurements.

The project processes Android **GNSS Logger** recordings collected on a narrow-gauge railway vehicle. A separate u-blox RTK GNSS receiver supplied positions to Android through mock locations; the phone simultaneously recorded gyroscope, accelerometer and orientation data.

**Status:** Research prototype. GNSS-based fitting of straight lines and circular arcs with **G1 continuity** is implemented and has been demonstrated on a selected 515 m test section. IMU ingestion, synchronization, chainage assignment and curvature-profile processing have been added experimentally. Reliable automatic reconstruction of the complete route, especially across GNSS gaps and transition curves, remains open.

## Processing workflow

### GNSS trajectory and geometry

1. **Read GNSS Logger records:** parse `Fix`, `Raw`, `UncalAccel`, `UncalGyro`, `OrientationDeg`, `GameRotationVector` and other available record types.
2. **Build a trajectory:** select mock-location fixes, filter reported horizontal accuracy, remove duplicates and stationary observations where appropriate, and split at significant time or spatial gaps.
3. **Transform coordinates:** convert ETRS89 geographic 3D coordinates (EPSG:4937) to Hungarian EOV with EOMA 1980 height (EPSG:10660), using pyproj/PROJ and the required correction grids.
4. **Estimate GNSS curvature:** use moving-window PCA-based quadratic fitting to estimate local curvature along the projected trajectory.
5. **Segment curvature:** approximate the profile with piecewise-constant curvature using dynamic programming and a segment-count penalty.
6. **Fit candidate elements:** adaptively fit straight lines and circular arcs against GNSS observations.
7. **Build and optimize an alignment:** assemble a `TrackAlignment` and refine its initial state, element lengths and arc curvatures with robust nonlinear least squares and nearest-point residuals.
8. **Export results:** measured points and fitted G1-continuous alignment can be exported to DXF for inspection in CAD/GIS software.

The alignment uses element length and signed curvature: zero for a straight line, positive for a left-hand arc and negative for a right-hand arc. Sequential propagation enforces **G1** (position and tangent) continuity, but not **G2** (curvature) continuity. Transition curves are not yet represented.

### Experimental IMU workflow

1. Read high-rate inertial records from the same GNSS Logger recording, including uncalibrated gyroscope and accelerometer observations and available attitude/orientation records.
2. Synchronize IMU observations with the GNSS time series; inspect time coverage, sampling intervals and gaps.
3. Estimate GNSS-derived speed and assign IMU observations a trajectory chainage using synchronized GNSS positions/times.
4. Estimate IMU-derived curvature from the appropriate yaw-rate component and vehicle speed, conceptually **κ = ω_z / v**, with coordinate-frame and sensor-orientation handling required in practice.
5. Resample the IMU curvature estimates along chainage and compare them with the GNSS-derived curvature profile.

**Important:** The IMU pipeline is an experimental analysis aid, not yet a validated GNSS/IMU fusion method or a production input to the global alignment optimizer. Gyroscope bias, phone-to-vehicle orientation, pitch/roll, low speeds, timing offsets and gaps can materially affect curvature. Do not divide by speed close to zero; mask or exclude stationary intervals. A phone-fixed orientation during measurement helps, but does not alone establish the vehicle yaw axis or remove sensor bias.

## Example GNSS alignment result

For one selected section of trajectory segment 0, approximate input chainage **6697.5–7212.5 m**, with **55 GNSS points**:

| Metric | Result |
| --- | ---: |
| Initial orthogonal-distance RMS | 69.76 cm |
| Final orthogonal-distance RMS | **2.72 cm** |
| Median distance | 1.38 cm |
| 95th percentile distance | 5.57 cm |
| Maximum distance | 9.08 cm |
| Non-monotonic projected chainages | 0 |

| Fitted element | Length | Curvature | Radius |
| --- | ---: | ---: | ---: |
| Straight | 328.932 m | 0 | Infinite |
| Right-hand circular arc | 159.385 m | -0.0049916 1/m | 200.34 m |
| Straight | 40.000 m | 0 | Infinite |

These are **results from one development test**, not a validated accuracy claim for the complete railway. The final element length is weakly constrained without an explicit endpoint condition. The values above describe the GNSS-only fit and must not be presented as IMU-enhanced results.

## Repository and entry points

The repository uses `src` imports (for example, `from src.models.alignment import TrackAlignment`). Core areas include:

- `src/io/`: GNSS Logger parsing.
- `src/models/`: trajectory, curvature and alignment data models.
- `src/geometry/`: line, circular-arc and curvature calculations.
- `src/processing/`: trajectory construction and curvature segmentation.
- `src/fitting/`: adaptive candidate fitting and continuous-alignment optimization.
- `scripts/`: exploratory tests, diagnostics and plots.

Known GNSS scripts include `test_gnss_logger.py`, `analyze_gnss_fixes.py`, `plot_gnss_trajectory.py`, `test_curvature.py`, `test_curvature_windows.py`, `test_curvature_segmentation.py` and `test_alignment_fit.py`.

IMU development has used `test_imu_synchronization.py` and `test_imu_curvature.py`, with functions such as `estimate_curvature_imu()`, `assign_imu_chainage()` and `resample_imu_curvature()`. Check their actual module locations and command-line configuration in your working tree before committing; this README does not assume a final public API for these experimental functions.

## Setup

Requirements: **Python 3.11+** and a working PROJ installation with the transformation grids for the selected coordinate operation.

From the repository root in Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
```

The project uses NumPy, pandas, matplotlib, SciPy and pyproj. Check that `pyproject.toml` declares the required dependencies. If necessary, install missing packages inside the project environment:

```powershell
.\.venv\Scripts\python.exe -m pip install scipy pyproj
```

### Coordinate transformation grids

The intended EPSG:4937 to EPSG:10660 operation requires `hu_bme_hd72corr.tif` and `hu_bme_geoid2014.tif`. Where necessary:

```powershell
.\.venv\Scripts\python.exe -m pyproj sync --file hu_bme_hd72corr.tif
.\.venv\Scripts\python.exe -m pyproj sync --file hu_bme_geoid2014.tif
```

Check operation availability with `pyproj.transformer.TransformerGroup`; do not silently accept a ballpark transformation for centimetre-level comparisons. The source altitude must be ellipsoidal for the intended 3D operation, so verify the altitude semantics of the mock-location source.

## Running analyses

1. Place the GNSS Logger recording under `data/raw/`.
2. Set `DATA_FILE` and other parameters in the relevant analysis script.
3. Run the desired script from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\test_alignment_fit.py
.\.venv\Scripts\python.exe scripts\test_imu_synchronization.py
.\.venv\Scripts\python.exe scripts\test_imu_curvature.py
```

The previously documented GNSS alignment test used `SEGMENT_ID = 0`, `START_S = 6697.5` and `END_S = 7212.5` m. Script parameters may have changed during later development. Plots and diagnostic outputs should be written under `data/results/` and kept outside version control.

For IMU diagnostics, examine synchronized observation counts, GNSS-derived speed, gyroscope sampling, stationary masks, chainage coverage and GNSS/IMU curvature agreement. Plot both profiles against the **same chainage axis** before using the IMU signal to guide geometry segmentation.

## Data quality and limitations

- The Android `SolutionType` field was empty in the examined recording. `MockLocation=1` and small `AccuracyMeters` suggest an external receiver, but do **not** independently verify RTK FIX status.
- The GNSS trajectory filter has used a reported accuracy threshold of **0.20 m**; reported accuracy is not necessarily a statistical standard deviation.
- Stationary GNSS points at the start/end of recordings can distort trajectory length and chainage and should be removed or handled separately.
- GNSS gaps, missing curvature estimates and missing observations are distinct issues. Geometry provisionally filled across gaps is **not observed track geometry**.
- Small local curvature does not prove that a long section is straight. Check adaptive element fitting and global residuals.
- GNSS sampling may be too sparse to resolve short transition curves. IMU data may help, but its calibration and chainage registration need independent validation.
- Gyroscope-derived curvature is unstable at low speed and sensitive to bias and reference-frame conventions; uncalibrated acceleration is not a direct substitute for yaw rate.
- Nearest-point fitting can poorly constrain endpoint lengths. Monotonic chainage assignment and endpoint conditions remain important.
- Antenna offset from the physical track centerline, vehicle attitude and cant/roll effects must be accounted for before claiming centimetre-level track-axis accuracy.
- Full-route reconstruction and a globally validated GNSS/IMU solution have **not** been demonstrated.

## Next development steps

- Validate IMU time alignment, gyro-axis/sign convention, bias correction and curvature estimates on selected well-observed line/arc sections.
- Use IMU curvature as supporting evidence for segmentation, especially where GNSS sampling is sparse, while retaining independent GNSS residual checks.
- Improve endpoint constraints, monotonic chainage handling and long-route fitting with overlapping windows.
- Merge redundant elements and improve model selection.
- Add transition curves (such as clothoids) and, where appropriate, G2 continuity.
- Validate against independently surveyed track geometry.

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

For reproducibility, record the input filename, time conventions, filtering thresholds, GNSS/IMU synchronization settings, gyro calibration and axis conventions, PROJ operation, software versions and optimization settings. The example GNSS statistics above are from a development run, not a packaged reference dataset.
