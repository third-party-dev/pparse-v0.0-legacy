"""PaddlePaddle layout. Source: docs/formats/FORMAT-paddle.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "paddle",
    "PaddlePaddle inference model (.pdmodel + .pdiparams)",
    "The program is a protobuf (or JSON in Paddle 3); the parameters file is tensor records back to back, in the order of the persistable variables' names.",
    facts=[".pdmodel: protobuf ProgramDesc", ".json: Paddle 3 programs", ".pdiparams: no index", "Training files .pdparams are pickles"],
)
d.file("inference.pdmodel", [
    P(10, "meta", "block 0", "variables and operators"),
    P(1.4, "header", "version"),
    P(2.4, "meta", "op versions"),
], ruler=["0", "834,098", "834,102", "834,719"])
f = d.file("inference.pdiparams", [
    P(4, "data", "tensor record"),
    P(4, "data", "tensor record"),
    P(2, "more", "more records"),
], note="variables in sorted name order")
d.zoom(f, 0, "One tensor record", [
    P(1.6, "header", "version", "u32 = 0"),
    P(2, "header", "LoD", "levels, offsets"),
    P(1.6, "header", "version", "u32"),
    P(1.6, "header", "desc size"),
    P(2.6, "meta", "TensorDesc", "type, dims"),
    P(5, "data", "raw values"),
])
d.closing("Records have no names: the variable list in the program, sorted, says which record is which.")
d.save()
