"""PyTorch ExecuTorch layout. Source: docs/formats/FORMAT-executorch.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "executorch",
    "ExecuTorch program (.pte)",
    "A FlatBuffer program with the identifier ET12, an extended header saying where large data segments start, then those segments.",
    facts=["Identifier ET12 at byte 4", "Little-endian", "Extended header eh00 at byte 8", "Weights in segments after the program"],
)
f = d.file("model.pte", [
    P(1.6, "index", "root offset", "4 bytes"),
    P(1.4, "magic", "ET12"),
    P(2.6, "header", "extended header", "eh00, sizes"),
    P(0.8, "pad", "pad"),
    P(5, "meta", "program", "plans, operators, values"),
    P(0.8, "pad", "pad"),
    P(6, "data", "segments", "constant data, delegate blobs"),
], ruler=["0", "4", "8", None, None, None, None, None])
d.zoom(f, 2, "The extended header", [
    P(1.6, "magic", "eh00"),
    P(2, "header", "header length"),
    P(2.4, "header", "program size"),
    P(2.6, "index", "segment base", "start of segments"),
    P(2.4, "header", "segment size"),
], ruler=["8", "12", "16", "24", "32", "40"])
d.link(f, 2, f, 6, "segment base")
d.closing("Offsets inside the program's segment table count from the segment base, not from the start of the file.")
d.save()
