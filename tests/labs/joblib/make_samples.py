"""Runs INSIDE the docker container (see gen.py): writes joblib samples with real joblib/numpy/sklearn.

Never imported by pparse or the unit tests.
"""

import json
import sys

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LinearRegression

out = sys.argv[1]
info = {"joblib": joblib.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__, "python": sys.version.split()[0]}

arrays = {
    "f4": np.arange(5, dtype="<f4"),
    "f8c": np.arange(6, dtype="<f8").reshape(2, 3),
    "f8f": np.asfortranarray(np.arange(6, dtype="<f8").reshape(2, 3)),
    "i8": np.array([1, -2, 3], dtype="<i8"),
    "u1": np.array([1, 2, 255], dtype="u1"),
    "bool": np.array([True, False, True]),
    "be": np.array([1.5, 2.5], dtype=">f4"),
    "c8": np.array([1 + 2j], dtype="<c8"),
    "scalar": np.array(3.25, dtype="<f8"),
    "empty": np.zeros((0, 4), dtype="<f4"),
    "obj": np.array(["a", None, 3], dtype=object),
    "str": np.array(["ab", "cde"]),
}
samples = {}
for proto in (2, 3, 4, 5):
    name = f"arrays-p{proto}.joblib"
    joblib.dump(arrays, f"{out}/{name}", protocol=proto)
    samples[name] = {"protocol": proto, "compress": None}
for comp in ("zlib", "gzip", "bz2", "xz", "lzma", "lz4"):
    name = f"arrays-{comp}.joblib"
    try:
        joblib.dump(arrays, f"{out}/{name}", compress=(comp, 3))
        samples[name] = {"protocol": "default", "compress": comp}
    except Exception as e:  # lz4 needs the lz4 package
        samples[name] = {"error": repr(e)}
joblib.dump({"a": np.arange(3, dtype="<f4")}, f"{out}/small-default-compress3.joblib", compress=3)
samples["small-default-compress3.joblib"] = {"compress": "3 (default compressor)"}
x = np.arange(20, dtype="<f8").reshape(10, 2)
model = LinearRegression().fit(x, x @ np.array([1.5, -2.0]) + 0.25)
joblib.dump(model, f"{out}/linreg.joblib")
samples["linreg.joblib"] = {"model": "LinearRegression", "coef": model.coef_.tolist(), "intercept": float(model.intercept_)}
joblib.dump(arrays["f4"], f"{out}/bare-array.joblib")
samples["bare-array.joblib"] = {"root": "ndarray f4"}
expect = {k: {"dtype": str(v.dtype), "shape": list(v.shape), "fortran": bool(v.flags.f_contiguous and not v.flags.c_contiguous), "nbytes": int(v.nbytes), "hex": v.tobytes(order="A").hex() if v.dtype != object else None} for k, v in arrays.items()}
json.dump({"versions": info, "samples": samples, "arrays": expect}, open(f"{out}/manifest.json", "w"), indent=2)
print(json.dumps(info))
