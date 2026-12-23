"""LiteRT-LM bundle layout. Source: docs/formats/FORMAT-litertlm.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "litertlm",
    "LiteRT-LM bundle (.litertlm)",
    "A 32-byte header, a FlatBuffer listing sections, then the sections (models, tokenizer, settings), each starting on a 16 KiB boundary.",
    facts=["Signature LITERTLM", "Little-endian", "Sections aligned to 16 KiB", "Each section may carry a SHA-256"],
)
f = d.file("model.litertlm", [
    P(2, "magic", "LITERTLM", "8 bytes"),
    P(1.6, "header", "version", "12 bytes"),
    P(1, "pad", "zero"),
    P(1.6, "index", "header end", "8 bytes"),
    P(3, "index", "metadata", "section list"),
    P(1, "pad", "gap"),
    P(5, "nested", "section", "e.g. a TFLite model"),
    P(1, "pad", "gap"),
    P(3, "nested", "section", "tokenizer"),
    P(1.6, "more", "more sections"),
], ruler=["0", "8", "20", "24", "32", None, None, None, None, None, None])
d.zoom(f, 4, "One entry of the section list", [
    P(2.4, "index", "begin offset"),
    P(2.4, "index", "end offset"),
    P(2.6, "meta", "data type", "TFLiteModel, ..."),
    P(3, "meta", "items", "sha256, model type"),
])
d.closing("pparse opens each section with the parser for its type; a zlib-compressed tokenizer is decoded on demand.")
d.save()
