"""Samsung ENN NNC layout. Source: docs/formats/FORMAT-nnc.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "nnc",
    "Samsung Exynos NPU model (.nnc)",
    "An NNC3 header with a section list, then a FlatBuffer describing the model, then the compiled NPU program and its data.",
    facts=["Signature NNC3", "Little-endian", "Parts aligned to 4 KiB", "Some header padding is leftover memory"],
)
f = d.file("model.nnc", [
    P(1.6, "magic", "NNC3", "+ header"),
    P(1.6, "pad", "padding", "to 0x1000"),
    P(3, "meta", "ENNC FlatBuffer", "model"),
    P(2, "header", "NCP header"),
    P(2.6, "index", "vectors", "addresses, memory"),
    P(6, "code", "NPU program and data"),
], ruler=["0", "0x38", "0x1000", "0x3000", "0x322c", None, None])
d.zoom(f, 0, "The NNC3 header", [
    P(1.4, "magic", "NNC3"),
    P(1.6, "header", "version"),
    P(2.4, "index", "FlatBuffer offset"),
    P(1.4, "opaque", "pad"),
    P(2.4, "header", "FlatBuffer size"),
    P(2, "header", "sections"),
    P(3, "index", "section list", "offset, size"),
], ruler=["0", "4", "8", "12", "16", "24", "32", "56"])
d.closing("Ruler offsets come from the FSRCNN sample. The padding words marked 'pad' hold leftover memory and are never checked.")
d.save()
