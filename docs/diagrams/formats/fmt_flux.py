"""Julia Flux (BSON.jl) layout. Source: docs/formats/FORMAT-flux.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "flux",
    "Flux model saved with BSON.jl (.bson)",
    "One BSON document whose values describe Julia objects: each struct names its type and lists its fields, and arrays carry raw column-major bytes.",
    facts=["BSON: starts with the document size", "Little-endian", "Arrays are column-major", "Repeated objects use back-references"],
)
f = d.file("model.bson", [
    P(1.6, "header", "size", "4 bytes"),
    P(9, "meta", "model", "struct: Chain(Dense, ...)"),
    P(3, "meta", "_backrefs", "shared objects"),
    P(1, "pad", "00", "end"),
], ruler=["0", "4", None, None, "7,873"])
s = d.zoom(f, 1, "A struct document", [
    P(2, "meta", "tag", '"struct"'),
    P(3, "meta", "type", "Flux.Dense"),
    P(5, "meta", "data", "its fields, in order"),
])
d.zoom(s, 2, "An array field", [
    P(2, "meta", "tag", '"array"'),
    P(2, "meta", "type", "Float32"),
    P(2, "meta", "size", "[2, 3]"),
    P(5, "data", "data", "binary, column-major"),
])
d.closing("The ruler end comes from a 7,873-byte sample. A struct's fields follow the order of the Julia type's definition.")
d.save()
