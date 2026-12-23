"""Oracle: tiny CatBoost models plus what the framework says about them. Lab-only (numpy, catboost CPU)."""

import json
import sys
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor, Pool

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(3)
X = rng.normal(size=(120, 3))
colors = rng.choice(["red", "green", "blue", "gray"], 120)
common = dict(iterations=3, depth=2, verbose=False, random_seed=1, thread_count=1, allow_writing_files=False)
cats = [[*map(float, row), str(c)] for row, c in zip(X, colors)]
runs = {
    "regression": (CatBoostRegressor(**common), Pool(X, X[:, 0] + X[:, 1])),
    "multiclass": (CatBoostClassifier(**common), Pool(X, rng.integers(0, 3, 120))),
    "categorical": (CatBoostClassifier(**common, one_hot_max_size=2), Pool(cats, ((colors == "red") | (X[:, 0] > 0.5)).astype(int), cat_features=[3])),
    "lossguide": (CatBoostRegressor(**common, grow_policy="Lossguide", max_leaves=4), Pool(X, X[:, 0] * X[:, 1])),
}
for name, (model, pool) in runs.items():
    model.fit(pool)
    model.save_model(str(out / f"{name}.cbm"))
    model.save_model(str(out / "tmp.json"), format="json", pool=pool)
    dump = json.loads((out / "tmp.json").read_text())
    (out / "tmp.json").unlink()
    scale, bias = model.get_scale_and_bias()
    dump = {k: dump.get(k) for k in ("oblivious_trees", "trees", "features_info")}
    dump.update(scale=scale, bias=bias if isinstance(bias, list) else [bias], tree_count=model.tree_count_)
    (out / f"{name}.oracle.json").write_text(json.dumps(dump))
