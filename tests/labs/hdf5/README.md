# HDF5 lab (TASK-18.1)

Oracle tools; never imported by pparse or the unit tests.

- `gen.py OUTDIR`: writes the small samples in `samples/` with h5py (`pip install h5py` in a venv; used h5py 3.16.0, HDF5 2.0.0).
- `explore.py FILE`: throw-away structure walker used for FORMAT-hdf5.md. Prints each object header message, verifies
  checksums and reports byte coverage. Not a reference implementation: recursive, no hostile-input checks.
- `fixtures.py OUTDIR`: writes the unit-test fixtures of `tests/data/hdf5` and `oracle.json` (what h5py reads
  from them). A fixture that exists is kept; delete it to renew it.
- `gen.py OUTDIR phase3`: writes the larger samples of TASK-18.1.3 (`deep-`, `earray-`, `btree2-{v110,latest}.h5`,
  0.1 to 0.85 MB each; not for git).
- `fixtures.py DIR --lab`: writes only `DIR/oracle.json`, for every `.h5` in `DIR`. The unit tests
  (`tests/unit/test_hdf5_dense.py`) compare the lab samples with it when both are there.
- `explore.py` sizes the record-count field of a version 2 B-tree pointer per level; the library uses the leaf's
  width at every level (FORMAT-hdf5.md). It is right for depth 1 only, and does not read the newer structures.
