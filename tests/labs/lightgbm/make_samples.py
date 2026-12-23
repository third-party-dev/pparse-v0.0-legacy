"""Oracle: produce tiny LightGBM text models and record what the framework says about them.

Lab-only (needs numpy and lightgbm, CPU build); pparse never imports these.
    python make_samples.py ../../data/lightgbm
"""

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
X = rng.normal(size=(200, 4))
X[:, 3] = rng.integers(0, 40, 200)
X[::11, 0] = np.nan
base = dict(num_leaves=4, min_data_in_leaf=5, verbosity=-1, seed=1, deterministic=True, num_threads=1, min_data_per_group=5)
variants = {
    "regression": (dict(objective="regression"), np.nan_to_num(X[:, 0]) + X[:, 1], {}),
    "multiclass": (dict(objective="multiclass", num_class=3), rng.integers(0, 3, 200), {}),
    "categorical": (dict(objective="binary"), np.isin(X[:, 3], [1, 2, 3, 37, 38]).astype(int), {"categorical_feature": [3]}),
    "linear": (dict(objective="regression", linear_tree=True), 2 * np.nan_to_num(X[:, 0]) + X[:, 2], {}),
}
for name, (params, y, data_kw) in variants.items():
    booster = lgb.train({**base, **params}, lgb.Dataset(X, y, **data_kw), num_boost_round=2)
    text = booster.model_to_string()
    (out / f"{name}.txt").write_text(text)
    dump = booster.dump_model()
    trees = []
    for info in dump["tree_info"]:
        splits, leaves, stack = [], 0, [info["tree_structure"]]
        while stack:
            node = stack.pop()
            if "split_feature" in node:
                splits.append(dict(index=node["split_index"], feature=node["split_feature"], decision=node["decision_type"], default_left=node["default_left"], missing=node["missing_type"], threshold=node["threshold"]))
                stack += [node["left_child"], node["right_child"]]
            else:
                leaves += 1
        trees.append(dict(num_leaves=info["num_leaves"], num_cat=info["num_cat"], leaves=leaves, splits=sorted(splits, key=lambda s: s["index"])))
    (out / f"{name}.oracle.json").write_text(json.dumps(dict(lightgbm=lgb.__version__, feature_names=dump["feature_names"], num_class=dump["num_class"], trees=trees)))
