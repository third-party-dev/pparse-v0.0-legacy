"""Graphviz DOT layout. Source: docs/formats/FORMAT-dot.md (Structures)."""

from layout import Layout, P

d = Layout(
    "dot",
    "Graphviz graph (.dot, .gv)",
    "A text file of statements: nodes, edges between them, and default attributes. Some tools export model graphs this way.",
    facts=["Plain text", "No weights", "Edges written as a -> b", "Labels carry operator names"],
)
f = d.file("graph.dot", [
    P(2.4, "header", "digraph G {"),
    P(3, "meta", "defaults", "node [shape=box]"),
    P(3, "meta", "node", "conv1 [label=...]"),
    P(3, "meta", "edge", "input -> conv1"),
    P(2, "more", "more statements"),
    P(1, "header", "}"),
])
d.zoom(f, 2, "A node exported from a model: the label packs the details", [
    P(2, "meta", "ID", "conv1"),
    P(5, "meta", "label", "Conv (op#0), input0 x"),
    P(3, "meta", "shape", "box = operator"),
])
d.closing("The graph's structure is exact; operator types and tensor names are recovered from the label text by convention.")
d.save()
