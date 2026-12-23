"""MLIR bytecode layout. Source: docs/formats/FORMAT-mlir.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "mlir",
    "MLIR bytecode (.mlirbc)",
    "A magic number, a version and the producer, then numbered sections: dialects, attributes and types, the program itself (IR) and resources.",
    facts=["Magic ML\\xefR", "Numbers use a compact varint", "Each section: id, length, payload", "Text MLIR (.mlir) is also read"],
)
f = d.file("module.mlirbc", [
    P(1.4, "magic", "ML\\xefR"),
    P(1, "header", "version"),
    P(2.2, "header", "producer", "MLIR24.0.0git"),
    P(2, "meta", "dialects", "section 1"),
    P(2.2, "index", "attr offsets", "section 3"),
    P(2.6, "meta", "attrs, types", "section 2"),
    P(2.6, "meta", "IR", "section 4"),
    P(1.8, "index", "resource offsets", "section 6"),
    P(2.4, "data", "resources", "section 5"),
], ruler=["0", "4", "5", "19", "43", "69", "129", "181", "192", "361"])
d.zoom(f, 6, "Every section starts the same way", [
    P(2, "header", "id", "+ align flag"),
    P(2, "header", "length", "varint"),
    P(2, "pad", "alignment", "if flagged"),
    P(6, "meta", "payload"),
])
d.closing("Ruler offsets come from a 361-byte sample. Large constants usually sit in the resources section.")
d.save()
