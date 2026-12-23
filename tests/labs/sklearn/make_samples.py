"""Small scikit-learn models and the values scikit-learn itself reports for them (the test oracle).

Needs scikit-learn, joblib, numpy (never imported by pparse): ``python make_samples.py tests/data/sklearn``.
"""

import hashlib
import json
import pickle
import sys
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

out = Path(sys.argv[1])
x = np.arange(24, dtype=np.float64).reshape(8, 3) % 7
y = np.array([0, 1] * 4)
pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(C=0.5))]).fit(x, y)
forest = RandomForestClassifier(n_estimators=2, max_depth=2, random_state=0).fit(x, y)
models = {
    "pipeline-p2.pkl": (pipe, lambda p: pickle.dump(pipe, p, protocol=2)),
    "pipeline-p4.pkl": (pipe, lambda p: pickle.dump(pipe, p, protocol=4)),
    "pipeline.joblib": (pipe, lambda p: joblib.dump(pipe, p)),
    "forest-p5.pkl": (forest, lambda p: pickle.dump(forest, p, protocol=5)),
}
oracle = {"sklearn": sklearn.__version__, "files": {}}
for name, (model, write) in models.items():
    with open(out / name, "wb") as handle:
        write(handle)
    arrays = {}
    if model is pipe:
        for step, est in model.steps:
            for attr, value in vars(est).items():
                if isinstance(value, np.ndarray) and value.dtype.kind in "fi":
                    arrays[f"{step}.{attr}"] = [list(value.shape), hashlib.sha256(value.tobytes("A")).hexdigest()]
    oracle["files"][name] = arrays
(out / "oracle.json").write_text(json.dumps(oracle, indent=1) + "\n")
