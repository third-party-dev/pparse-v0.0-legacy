"""Imagination IMGDNN layout. Source: docs/formats/FORMAT-imgdnn.md."""

from layout import Layout, P

d = Layout(
    "imgdnn",
    "Imagination IMGDNN binary",
    "Only the signature is known. The rest of the file is kept as one block of raw bytes.",
    facts=["Recognized by its first bytes", "Structure unknown"],
)
d.file("model.bin", [
    P(1.6, "magic", "signature", "bytes 0 to 6"),
    P(12, "opaque", "imgdnn_data", "not decoded"),
], ruler=["0", "7", None])
d.closing("The block is not called padding or zeros: nothing is claimed about its contents.")
d.save()
