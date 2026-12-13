# joblib lab (TASK-101)

Oracle scripts for the joblib fixtures in `tests/data/joblib`. Never imported by pparse or the
unit tests; joblib, numpy and scikit-learn are installed only inside a throw-away docker
container (CPU-only wheels).

- `make_samples.py` runs inside the container: writes the samples and `manifest.json`
  (versions, per-sample options, and for every array its dtype, shape, order, nbytes and the
  hex of its bytes in written order).
- `gen.py` runs it with `python:3.12-slim` and copies the results: `python3 tests/labs/joblib/gen.py`.

Samples (about 12 KiB in all): `arrays-p2..p5` (12 arrays: f4, C and F order f8, i8, u1, bool,
big-endian f4, c8, 0-d, empty, object, U3; pickle protocols 2-5), `arrays-<zlib|gzip|bz2|xz|lzma|lz4>`
(whole-file compression, default protocol), `small-default-compress3` (compress=3: zlib),
`bare-array` (an ndarray as the root), `linreg` (a fitted scikit-learn LinearRegression).

Layout notes: docs/formats/FORMAT-joblib.md.
