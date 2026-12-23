"""BSON layout. Source: docs/formats/FORMAT-bson.md (Structures)."""

from layout import Layout, P

d = Layout(
    "bson",
    "BSON documents (.bson)",
    "One or more documents back to back. Each starts with its own total size and ends with a zero byte.",
    facts=["No signature", "Little-endian", "Every value has a type byte and a name", "Sizes let a reader skip whole documents"],
)
f = d.file("data.bson", [
    P(5, "meta", "document 1"),
    P(5, "meta", "document 2"),
    P(2, "more", "more documents"),
])
doc = d.zoom(f, 0, "Inside a document", [
    P(1.6, "header", "size", "4 bytes"),
    P(3, "meta", "element"),
    P(3, "meta", "element"),
    P(2, "more", "more elements"),
    P(1, "pad", "00", "end"),
])
d.zoom(doc, 1, "One element", [
    P(1.6, "header", "type", "1 byte"),
    P(3, "meta", "name", "text, ends in 00"),
    P(5, "data", "value", "number, text, binary, document, ..."),
])
d.closing("A value can itself be a document or an array, so a file is a tree; binary values carry their own length.")
d.save()
