"""Java Object Serialization layout. Source: docs/formats/FORMAT-java-serialization.md."""

from layout import Layout, P

d = Layout(
    "java-serialization",
    "Java serialized objects (.ser, Weka .model)",
    "A 4-byte header, then a stream of tokens: each starts with one byte saying what follows (an object, a class description, a string, an array, ...).",
    facts=["Starts with AC ED 00 05", "Big-endian", "Objects can refer back to earlier ones", "Custom classes may write their own bytes"],
)
f = d.file("model.ser", [
    P(1.4, "magic", "AC ED", "magic"),
    P(1.2, "header", "00 05", "version"),
    P(4, "meta", "object", "73 ..."),
    P(2.4, "meta", "string", "74 ..."),
    P(2.6, "data", "array", "75 ..."),
    P(1.4, "index", "reference", "71 ..."),
    P(2, "more", "more tokens"),
], ruler=["0", "2", "4", None, None, None, None, None])
o = d.zoom(f, 2, "One object", [
    P(1, "header", "73"),
    P(5, "meta", "class description", "name, id, fields"),
    P(5, "data", "field values", "oldest class first"),
    P(2.4, "opaque", "custom data", "if the class adds any"),
])
d.closing("A reference token points to an object already seen by number, so shared and circular objects take no extra space.")
d.save()
