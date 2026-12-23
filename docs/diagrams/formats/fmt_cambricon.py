"""Cambricon offline model layout. Source: docs/formats/FORMAT-cambricon.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "cambricon",
    "Cambricon offline model (.cambricon)",
    "A compiled model for Cambricon chips. The common layout starts with \\x7fMEF, has a table of functions, and each function holds kernels with machine code and tensor descriptions.",
    facts=["Signature \\x7fMEF", "Little-endian", "Function table at 0x424", "An older layout starts with a version string"],
)
f = d.file("model.cambricon", [
    P(1.6, "magic", "\\x7fMEF", "+ date, name"),
    P(2.6, "opaque", "leftover", "to 0x400"),
    P(1.6, "header", "build", "records"),
    P(1.6, "index", "function table", "offset, size"),
    P(9, "meta", "function", "graph"),
    P(2, "more", "more functions"),
], ruler=["0", "0x2D", "0x400", "0x424", None, None, None])
g = d.zoom(f, 4, "One function", [
    P(1.8, "header", "wfcs", "graph header"),
    P(6, "code", "kernel", "hdxf ... ZLYF"),
    P(2.6, "meta", "inputs, outputs", "tensors"),
    P(1.4, "meta", "name"),
    P(1, "magic", "CDHB"),
])
d.zoom(g, 1, "One kernel: numbered sections", [
    P(2, "header", "hdxf", "size"),
    P(2.6, "meta", "section 2", "core version"),
    P(5, "code", "code, constants", "sections"),
    P(1.4, "magic", "ZLYF"),
])
d.link(f, 3, f, 4, "offset")
d.closing("The bytes before 0x400 are leftover writer memory; the runtime reads only a few fields from them.")
d.save()
