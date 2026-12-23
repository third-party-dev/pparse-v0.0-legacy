"""CatBoost model layout. Source: docs/formats/FORMAT-catboost.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "catboost",
    "CatBoost model (.cbm)",
    "The 4 letters CBM1, the size of the core, the core as a FlatBuffer (trees and settings), then optional extra parts.",
    facts=["Signature CBM1", "Little-endian", "Core is a FlatBuffer", "Extra parts are listed by the core"],
)
f = d.file("model.cbm", [
    P(1.4, "magic", "CBM1", "4 bytes"),
    P(1.6, "header", "core size", "4 bytes"),
    P(9, "meta", "model core", "trees, features, settings"),
    P(3, "data", "extra parts", "e.g. category counters"),
], ruler=["0", "4", "8", "8 + core size", None])
c = d.zoom(f, 2, "The model core", [
    P(1.6, "meta", "format version"),
    P(6, "data", "trees", "splits, leaf values"),
    P(3, "meta", "features", "borders, indexes"),
    P(3, "meta", "info map", "training settings"),
])
d.zoom(c, 1, "The trees (all trees share one set of arrays)", [
    P(2.4, "meta", "splits", "feature + border"),
    P(2, "index", "tree sizes", "splits per tree"),
    P(2.4, "index", "start offsets", "first split per tree"),
    P(3, "data", "leaf values", "doubles"),
    P(2, "data", "leaf weights"),
])
d.closing("A tree with k splits has 2^k leaves; tree sizes and start offsets cut the shared arrays into trees.")
d.save()
