"""ML.NET model layout. Source: docs/formats/FORMAT-mlnet.md (Repository file map, Model.key structures)."""

from layout import Layout, P

d = Layout(
    "mlnet",
    "ML.NET model (.zip)",
    "A zip holding one Model.key stream per pipeline step. Each stream has a 256-byte header, the step's own data, a string table and an end marker.",
    facts=["A zip archive", "Model.key starts with ML\\0MODEL", "Little-endian", "Strings stored as UTF-16"],
)
f = d.file("model.zip", [
    P(1.6, "meta", "version", "producer"),
    P(3, "nested", "Model.key", "a transform"),
    P(3, "nested", "Model.key", "the trainer"),
    P(2, "more", "more streams"),
    P(2, "meta", "schemas", "IDV"),
    P(2.4, "index", "zip directory"),
], ruler=["0", None, None, None, None, "3,337", "4,513"])
k = d.zoom(f, 2, "One Model.key stream", [
    P(2, "magic", "ML\\0MODEL", "8 bytes"),
    P(3, "header", "header", "versions, offsets, loader name"),
    P(1.4, "pad", "reserved"),
    P(5, "data", "component data", "e.g. trees, weights"),
    P(2, "index", "string table", "limits"),
    P(2, "meta", "strings", "UTF-16"),
    P(1.8, "magic", "LEDOM\\0LM", "end"),
], ruler=["0", "8", None, "256", None, None, None, None])
d.closing("The loader name in the header (for example a tree ensemble) says how to read the component data; pparse never runs the named code.")
d.save()
