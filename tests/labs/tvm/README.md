# TVM CPU oracle fixtures

Run the scripts in an otherwise empty data directory. For `legacy.py`,
use TLCpack CPU TVM 0.15.dev118+g51bdaec6e, NumPy 1.26, a local
`TEST_DATA_ROOT_PATH`, and `TOPHUB_LOCATION=NONE`. The legacy ELF is
lab-only. Set `TVM_LEGACY_ELF` to its local path to test its import blob.
For `modern.py` use apache-tvm 0.25.0 with apache-tvm-ffi 0.1.12.
See the format reference for hashes and byte ranges.
