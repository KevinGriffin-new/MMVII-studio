# Native MMVII foundation (offline)

This is execution infrastructure, **not** a complete native photogrammetry pipeline.
No Metashape executable, GPU or licence is needed for the MMVII runner or fake-process tests.
The native runner uses argument vectors, never a shell; it does not fetch software, grids,
models or licences. `PROJ_NETWORK=OFF` is set for that subprocess only. Install binaries
and required projection grids in advance. This is not a sandbox for an arbitrary executable.
No Metashape licensing or reference jobs are changed.

## Executable and diagnostics

Use **MMVII ▸ Executable…** to browse to the actual local executable, not its installation
folder. The preference persists in `QSettings("MMVII", "Studio")`, key `executables/mmvii`.
The backend works without a QApplication/display; QtCore is only needed for that store.
Precedence: explicit `exe=` > `MMVII_BIN` > saved path > PATH > repository-relative bin.
An invalid explicit/env/saved choice fails closed with its source in the diagnostic. A bad
`MMVII_BIN` no longer silently falls through to a different installation. Clear the saved
path to return to auto discovery. Windows batch scripts are not accepted as executables.

**MMVII ▸ Diagnostics (offline)…** invokes `MMVII` **with no arguments** from a temporary
working directory, with a 10-second timeout and cancellation. This listing convention is
implemented by [upstream src/main.cpp](https://github.com/micmac-V2/MMVII/blob/main/src/main.cpp).
It avoids unsupported `--version` and does not execute listed workload commands. ANSI colour
is stripped and inventory lines (`name => description`, `name: description`) are recognized;
unrecognized or failed listings remain unknown. The raw output is visible in the log.
A listing is not validation of a command's argument schema or completeness.

## Actual workflow status

| Workflow | Studio status |
| --- | --- |
| Image metadata, GCP reference setup | Existing support |
| Native `ImportGCP` | Background, cancellable, logged; validates newly written XML, requested names and finite coordinates |
| Display/compare independently produced MMVII orientations | Existing read-only support; does not compute orientation |
| Raw photos to usable feature matches and alignment | **Unsupported** |
| Orientation/bundle adjustment from imported tracks | **Not implemented** in Studio; needs validated inputs and command schemas |
| Native depth, multi-view cloud, DSM, orthomosaic | **Unsupported** |
| Legacy MicMac or external stereo provider | Not configured, probed or silently invoked |
| Metashape reference alignment/products | Optional, separate provider; unchanged |

Upstream has native calibration/orientation/bundle-adjustment commands, but names alone do
not create a verified Studio workflow. In particular:

- [Relative/global orientation pipeline](https://github.com/micmac-V2/MMVII/blob/main/src/PoseEstim/cAppli_OriRelPipeline.cpp)
  needs calibration and independently generated/imported tie-point tracks.
- [Basic feature matcher](https://github.com/micmac-V2/MMVII/blob/main/src/MatchTieP/cAppliMatchTiePBasic.cpp)
  is incomplete as an end-to-end usable match exporter in the investigated version.
- [Epipolar dense-match driver](https://github.com/micmac-V2/MMVII/blob/main/src/DenseMatch/EpipGenDenseMatch.cpp)
  calls legacy MicMac utilities or an external matcher. Pairwise disparity is not a complete
  native multi-view reconstruction.

These are implementation observations, not promises that every upstream revision behaves
identically. No guessed orientation CLI or automatic legacy fallback is exposed here.

## Job API and lifecycle

`mmvii.run_job(args, cwd, *, exe=None, cancel=None, on_log=None, job_dir=None,
expected_outputs=(), validate_outputs=None, timeout=600)` returns a `JobResult`.
Run it on a worker thread; `on_log` is called there with decoded **chunks**, not necessarily
whole lines. Callbacks must be quick/nonblocking; GUI code uses queued Qt signals.
Cancellation uses a `threading.Event`, so it does not depend on a worker's Qt event loop.
The GUI uses this backend for GCP import and diagnostics. Closing during a job requests
cancellation and defers closing until cleanup completes; close again afterward.

- stdout and stderr share a regular log file, so neither noisy output nor a descendant
  inheriting stdout can fill a pipe and deadlock the worker. UTF-8 is decoded incrementally,
  replacing invalid bytes. In-memory capture is the last 2 Mi characters; the log is complete.
- A POSIX child starts in a new session/process group. Cleanup sends TERM then KILL to that
  group, including remaining descendants even after the parent exits. Deliberately detached
  processes that create another session are outside that POSIX ownership boundary.
- Windows uses a kill-on-close Job Object. The process starts suspended, is assigned before
  it can spawn children, and its initial thread is resumed using Win32 APIs. Assignment/resume
  failure aborts the job rather than running without process ownership. This needs real Windows
  validation; no Windows host was used for this patch's tests.
- Cancellation, timeout, nonzero exit, launch errors and callback/validation exceptions are
  failures, never success. The parent is reaped and its owned descendants stopped. Callbacks
  cannot be forcibly preempted while executing Python; they must not block.
- `expected_outputs` must be nonempty files created/changed since the start. For semantic
  validation, supply `validate_outputs()` returning validated paths or raising an exception.
  Relative output paths (including callback results) resolve against the job's cwd.
  GCP import additionally checks changed XML and read-back. No output is deleted on failure.
- `job_dir` is created exclusively: existing logs are never overwritten. Its `output.log` and
  atomic `manifest.json` record argv, cwd, native provider, PID when available, start time
  (ISO UTC), elapsed seconds, exit code, terminal status, error and validated output paths.
  The manifest is not a resumable pipeline checkpoint. Without `job_dir`, logs are temporary.
- Existing `mmvii.run(args, cwd, timeout)` calls still return the full combined text and accept
  the new keyword options. Unlike `run_job`, that compatibility wrapper loads the full log
  into memory. `MMVIIError.cmd`/`.output` remain available. Timeouts now raise `MMVIITimeout`
  (also a `subprocess.TimeoutExpired`, preserving existing catches); cancellation raises
  `MMVIICancelled`, both `MMVIIError` subclasses.

Job logs contain local filenames and argv, not environment dumps or credentials. Review them
before sharing. They stay on disk until explicitly removed by the user. Cancellation is not
transactional: a command may already have changed its output files; retain backups if needed.

## Validation and next milestones

Run the suite from the repository root after installing `.[test]`:

```bash
QT_QPA_PLATFORM=offscreen python -m pytest -q
```

New backend tests use local fake Python subprocesses, including real child/grandchild trees,
not a real MMVII, photo dataset or GPU. Qt tests exercise saved preferences, event-loop
responsiveness, GCP worker wiring, diagnostics, cancellation and closing. Existing real-binary
roundtrip tests remain conditional; absent binaries/licenses produce skips. A few shebang-based
fixtures skip on Windows; generic runner/tree tests use Python's actual executable.

Next, independently validate a small imported-track fixture, calibration metadata and native
orientation/BA schemas. Only then add orientation with parsed camera outputs, accuracy checks,
timing and reproducible inputs. Separately prove one stereo pair, declare native versus legacy
or external dependencies, and validate disparity conventions before designing multi-view depth
products. The same 24-photo Mac dataset can benchmark a real integrated workflow once those
pieces exist. This patch has not run a real MMVII photo or M1 Max benchmark.

## Check an aerial reconstruction against two withheld targets

Use the [Agisoft aerial sample](https://www.agisoft.com/downloads/sample-data/) supplied by GeoScan.
Keep the original `Images`, `Metadata` and `Metashape` directories together. The check reads
the supplied project archives for camera names, marker IDs and pinned pixel measurements only.
It requires native MMVII and the optional OpenCV matcher in the Studio Python environment.
No Agisoft executable or network download is involved.

From the repository root, choose a new output directory and run

```sh
python scripts/check_aerial.py /path/to/sample /path/to/new-project --max-error-m 0.5
```

The example limit is a regression threshold for this small block. Omit it to report errors
without imposing a tolerance. A supplied limit applies separately to both constrained 3D
point errors and the absolute baseline error. Check the results against project requirements
before using any measurements. Two points cannot establish site-wide accuracy.

The script copies frames 049–058, 078–088 and 116–126, checks the wizard recommendation,
imports camera references with the supplied antenna offset, and registers the Sony DSC-RX1R
in the project database. After matching and native alignment it runs 12 initial bundle iterations.
Both comparisons start there and run 25 more iterations. Only the constrained run uses camera
centre priors during adjustment. Its 0.046 m position sigma is a modelling choice for this
sample, converted to model units. Both runs use camera positions for the final similarity fit.
Ground targets 7 and 11 enter only after adjustment.

Read `report.json` and each solution's `checks.csv`. Coordinates use UTM 36N (EPSG:32636)
and WGS84 ellipsoidal heights in metres. The baseline combines grid distance and height
difference. It is not a ground distance corrected for projection scale. Add the reported
origin to `local.ply` coordinates to recover grid coordinates. The PLY contains sparse points
and two triangulated targets identified by the `target` property. The script reads it back
before measuring. It leaves the input data untouched and refuses an existing output directory.

### Continue through dense stereo, DSM and orthomosaic

Run the following command with the original sample, the completed project from the previous
step and a new output directory. OpenCV is required for this opt-in check. Studio's usual
test suite runs without it.

```sh
python scripts/check_aerial_products.py /path/to/sample /path/to/new-project /path/to/products --max-error-m 0.5
```

Add `--verify-only` to recheck the exported files without rebuilding or changing them.
The optional threshold applies to each absolute cloud and DSM height residual and each
horizontal image displacement. The example value is a regression limit for this block.
A failed threshold leaves the report available for inspection.

The script transforms MMVII camera centres and rotations into the grid frame saved by the
sparse check. OpenCV StereoSGBM matches 29 consecutive pairs within the three flight strips
at quarter resolution. This is a sample-specific stereo workflow. Its 115–205 m depth
range, Sony calibration model and nadir geometry should be revisited for other flights.
It does not run MMVII DenseMatchEpipGen or require a MicMac v1 installation.

- `dense.ply` contains the median-height RGB observation in each 0.5 m cell with at least
  three stereo samples. Coordinates are double-precision UTM 36N with ellipsoidal heights.
- `dsm.tif` uses the same grid, fills gaps for two neighbour passes and declares remaining
  missing heights as GDAL nodata. This surface includes vegetation and buildings.
- `Grid/Studio-Ortho/ortho_dsm.tif` has 0.0625 m pixels and transparent gaps.
  `source_dsm.tif` identifies the source camera for each pixel. Zero indicates no coverage.
- `products-check.json` records coverage over the rectangular extent and errors at
  targets 7 and 11. Height differences use the median cloud height within 1 m and the
  DSM cell containing each target. Positive values mean the reconstruction is higher.

The image check uses a 25-pixel square template centred on a manually pinned image
measurement in the nearest pinned view. It searches within 24 output pixels of the survey
position and rejects missing coverage, low contrast, a correlation below 0.6 or a peak on
the search boundary. Offsets are measured at pixel centres. This is a local check using
the same imagery and withheld survey coordinates. Two points cannot certify the map,
and the output pixel spacing is not an accuracy estimate.

### Inventory and independent control check for the complete flight

```sh
python scripts/check_aerial_block.py /path/to/sample
python scripts/profile_aerial.py /path/to/sample /path/to/new-run --full-sparse --link-images
```

The first command only reads metadata and lists missing photos. The second runs a full
sparse reconstruction in a new directory. Omit `--link-images` to copy the input photos.
If you use symbolic links, keep the source directory in place. The 444 image names come
from the camera manifest, not the longer GNSS table. The check requires exactly one
matching reference per camera and all 444 files before starting reconstruction.

The supplied survey table contains 17 distinct target IDs. Target 12 has no manually
pinned observations. Targets 2 and 15 are disabled in the reference project. They join
the two earlier checks (7 and 11) in a fixed holdout set. The 12 remaining targets
determine a seven-parameter similarity transformation after each native adjustment.
No survey target coordinates enter bundle adjustment. Both solutions use identical
control IDs. Only the constrained adjustment has camera position priors. The code reads
camera names and pinned image observations from the archives, never adjusted poses.

`project/block-check.json` records checkpoint residuals (transformed minus survey,
metres) and horizontal and height RMSE over the four withheld points. The full run
allows up to one hour per native command and stops after sparse validation. The 32-photo stereo pairing and map checks are specific
to their original flight strips.

### Resource measurements and stereo comparison

```sh
python scripts/profile_aerial.py /path/to/sample /path/to/new-small-run
python scripts/compare_aerial_rectification.py /path/to/new-small-run/project /path/to/new-small-run/project/NativePair
```

The first command runs the existing 32-image sparse and dense product checks in fresh
processes. The output `profile.json` records elapsed wall time and exit status for each
stage, including failures. On macOS and Linux, Python and child peak resident sizes
are separate high-water marks from getrusage in MiB. They cannot be summed to obtain
concurrent memory consumption. The child field may exclude grandchildren. Other systems
report timing and status only.

The second command uses native MMVII EpipRectification on frames 54 and 55, reads
the rectified camera models and validity masks, then compares against OpenCV
rectification on the same pair. Both paths use OpenCV StereoSGBM and report the
median height within one metre of target 7. MMVII resamples full-resolution images
to disk before reduction. OpenCV starts with reduced JPEGs in memory. The recorded
times include those differences and are not a controlled kernel benchmark.
DenseMatchEpipGen requires a separate matching backend. This comparison does not
measure a native MMV1 or PSMNet matcher.
