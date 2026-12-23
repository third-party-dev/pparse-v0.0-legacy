"""XML layout. pparse lazy/xml (no FORMAT doc)."""

from layout import Layout, P

d = Layout(
    "xml",
    "XML text (.xml)",
    "Readable text: an optional declaration, then nested elements with attributes. OpenVINO and some exporters describe graphs this way.",
    facts=["Text, usually UTF-8", "Elements: <name attr=\"v\"> ... </name>", "One root element"],
)
f = d.file("model.xml", [
    P(2.4, "header", "<?xml ...?>", "declaration"),
    P(2, "meta", "<net>", "root element"),
    P(4, "meta", "<layers>", "child elements"),
    P(3, "meta", "<edges>"),
    P(1.6, "header", "</net>"),
])
d.zoom(f, 2, "One element", [
    P(2.4, "meta", "<layer", "start tag"),
    P(4, "meta", "id=\"3\" type=\"Const\"", "attributes"),
    P(3, "meta", "children", "<data .../>"),
    P(2, "meta", "</layer>"),
])
d.closing("pparse keeps the byte range of each element, so a large document can be explored a branch at a time.")
d.save()
