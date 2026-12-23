"""XGBoost model layout. Source: docs/formats/FORMAT-xgboost.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "xgboost",
    "XGBoost model (.ubj, .json, legacy .bin)",
    "Current models are one document (UBJSON or JSON): learner settings, then the booster with one entry per tree, each tree a set of parallel arrays.",
    facts=["UBJSON: big-endian, typed arrays", "JSON: same keys as text", "Legacy binary starts with binf"],
)
f = d.file("model.ubj", [
    P(1, "header", "{"),
    P(3, "meta", "attributes, features"),
    P(9, "data", "gradient_booster", "trees"),
    P(2.4, "meta", "objective"),
    P(2, "meta", "version"),
    P(1, "header", "}"),
])
t = d.zoom(f, 2, "One tree", [
    P(2, "meta", "tree_param", "node count"),
    P(2.4, "data", "split_indices", "feature per node"),
    P(2.6, "data", "split_conditions", "thresholds"),
    P(2.4, "data", "left, right children"),
    P(2.4, "data", "base_weights", "leaf values"),
])
d.closing("Each array has one value per node, so node k is read from position k of every array.")
d.save()
