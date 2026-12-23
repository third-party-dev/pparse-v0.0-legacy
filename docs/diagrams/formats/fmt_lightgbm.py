"""LightGBM text model layout. Source: docs/formats/FORMAT-lightgbm.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "lightgbm",
    "LightGBM model (.txt)",
    "A text file: a header of key=value lines, one block per tree, then feature importances and the training parameters.",
    facts=["Starts with the line tree", "Plain text, one setting per line", "Header lists each tree's size", "Numbers are written in decimal"],
)
f = d.file("model.txt", [
    P(1, "magic", "tree"),
    P(3, "meta", "header", "version, features, tree sizes"),
    P(3, "data", "Tree=0"),
    P(3, "data", "Tree=1"),
    P(1.6, "more", "more trees"),
    P(1.8, "header", "end of trees"),
    P(2.4, "meta", "importances"),
    P(2.6, "meta", "parameters", "training settings"),
])
d.zoom(f, 2, "One tree block (lines of numbers)", [
    P(1.6, "meta", "num_leaves"),
    P(2.4, "data", "split_feature", "per node"),
    P(2, "data", "threshold", "per node"),
    P(2.4, "data", "left, right child", "per node"),
    P(2.4, "data", "leaf_value", "per leaf"),
])
d.link(f, 1, f, 2, "tree_sizes")
d.closing("The header's tree_sizes line gives each tree block's length in bytes, so one tree can be found without reading the others.")
d.save()
