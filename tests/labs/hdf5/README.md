# HDF5 lab (TASK-18.1)

Oracle tools; never imported by pparse or the unit tests.

- `gen.py OUTDIR`: writes the small samples in `samples/` with h5py (`pip install h5py` in a venv; used h5py 3.16.0, HDF5 2.0.0).
- `explore.py FILE`: throw-away structure walker used for FORMAT-hdf5.md. Prints each object header message, verifies
  checksums and reports byte coverage. Not a reference implementation: recursive, no hostile-input checks.
- `fixtures.py OUTDIR`: writes the unit-test fixtures of `tests/data/hdf5` and `oracle.json` (what h5py reads
  from them). A fixture that exists is kept; delete it to renew it.
