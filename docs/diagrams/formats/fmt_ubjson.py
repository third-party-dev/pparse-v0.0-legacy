"""UBJSON layout. Source: docs/formats/FORMAT-ubjson.md (Structures)."""

from layout import Layout, P

d = Layout(
    "ubjson",
    "Universal Binary JSON (.ubj)",
    "JSON values written in binary: a one-letter marker says the type, then the value. Arrays can declare one type and a count, so numbers pack tightly.",
    facts=["No signature", "Big-endian", "Markers are ASCII letters", "Used by XGBoost .ubj models"],
)
f = d.file("model.ubj", [
    P(1, "header", "{", "object"),
    P(2.4, "meta", "key", "length + text"),
    P(5, "data", "typed array", "[$d#L n values"),
    P(2.4, "meta", "key"),
    P(2.4, "meta", "value"),
    P(1.6, "more", "more"),
    P(1, "header", "}"),
])
d.zoom(f, 2, "A typed array: one type, one count, then the numbers", [
    P(1, "header", "["),
    P(1.6, "header", "$ d", "all float32"),
    P(2.4, "header", "# L n", "count, int64"),
    P(7, "data", "n values", "4 bytes each, no markers"),
])
d.closing("Without the count, an array ends with ']' and every value carries its own marker.")
d.save()
