"""Write tests/data/xgboost with a real XGBoost (synthetic data) and record its own answers as the oracle.

    pip install --no-deps xgboost==1.7.6      # legacy binary, JSON, UBJSON, text dump
    pip install --no-deps xgboost-cpu==3.5.0  # categories, vector leaves
    python make_samples.py OUTPUT_DIR         # run once per version
"""

import json
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb

out = Path(sys.argv[1])
major = int(xgb.__version__.split(".")[0])
rng = np.random.default_rng(7)
X = rng.normal(size=(120, 4)).astype("f4").round(3)
X[rng.random(X.shape) < 0.15] = np.nan
filled = np.nan_to_num(X)
y = (filled[:, 0] + filled[:, 1] * filled[:, 2] > 0).astype("f4")
rows = X[:12]


def save(name, params, label, formats, data=X, rounds=2, names=None, **matrix):
    train = xgb.DMatrix(data, label=label, feature_names=names, **matrix)
    booster = xgb.train(dict(max_depth=2, seed=1, nthread=1, **params), train, rounds)
    probe = xgb.DMatrix(data[:12], feature_names=names, **matrix)
    oracle = dict(xgboost=xgb.__version__, rows=[[None if np.isnan(v) else float(v) for v in row] for row in data[:12]])
    oracle["margin"] = np.asarray(booster.predict(probe, output_margin=True), "f8").tolist()
    if params.get("booster") != "gblinear":
        oracle["leaf"] = booster.predict(probe, pred_leaf=True, strict_shape="multi_strategy" not in params).astype(int).reshape(12, -1).tolist()
        if "multi_strategy" not in params:
            oracle["trees"] = [json.loads(tree) for tree in booster.get_dump(dump_format="json", with_stats=True)]
    for suffix, raw in formats.items():
        if suffix == "txt":
            booster.dump_model(str(out / f"{name}.txt"), with_stats=True)
        else:
            (out / f"{name}.{suffix}").write_bytes(bytes(booster.save_raw(raw_format=raw)))
    (out / f"{name}.oracle.json").write_text(json.dumps(oracle))


if major == 1:
    every = {"json": "json", "ubj": "ubj", "model": "deprecated"}
    binary = dict(objective="binary:logistic")
    save("gbtree", binary, y, {**every, "txt": None}, names=["alpha", "beta", "gamma", "delta"])
    save("dart", dict(booster="dart", rate_drop=0.5, one_drop=1, **binary), y, every, rounds=3)
    save("gblinear", dict(booster="gblinear", updater="coord_descent", **binary), y, every)
    three = np.digitize(np.nan_to_num(X[:, 0]), [-0.4, 0.4]).astype("f4")
    save("multiclass", dict(objective="multi:softprob", num_class=3), three, {"ubj": "ubj", "model": "deprecated"})
else:
    cats = np.column_stack([rng.integers(0, 6, 120), filled[:, 1]]).astype("f4")
    target = np.isin(cats[:, 0], [1, 4]) * 2.0 + cats[:, 1]
    save("categorical", dict(tree_method="hist", max_cat_to_onehot=1), target, {"json": "json", "ubj": "ubj"},
         data=cats, feature_types=["c", "q"], enable_categorical=True)
    both = np.column_stack([y, filled[:, 3]])
    save("vector_leaf", dict(tree_method="hist", multi_strategy="multi_output_tree"), both, {"ubj": "ubj"})
