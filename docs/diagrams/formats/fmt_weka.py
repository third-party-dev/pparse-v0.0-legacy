"""Weka model layout. Source: docs/formats/FORMAT-weka.md, FORMAT-java-serialization.md."""

from layout import Layout, P

d = Layout(
    "weka",
    "Weka model (.model)",
    "Java serialized objects: the classifier first (for example a J48 tree), optionally followed by the training data header. Often gzip-compressed.",
    facts=["Java serialization (AC ED 00 05)", "May be gzipped", "Big-endian"],
)
f = d.file("j48.model", [
    P(1.4, "magic", "AC ED 00 05"),
    P(8, "meta", "classifier", "J48: settings and tree"),
    P(3, "meta", "Instances", "attribute names, classes"),
], ruler=["0", "4", "3,162", "3,208"])
d.zoom(f, 1, "The J48 classifier", [
    P(3, "meta", "class description", "name, fields"),
    P(2.4, "meta", "settings", "confidence, min objects"),
    P(5, "data", "m_root", "the decision tree"),
])
d.closing("Ruler offsets come from a small generated model; the classifier part alone is a complete file too.")
d.save()
