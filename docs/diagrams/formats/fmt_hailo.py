"""Hailo HEF layout. Source: docs/formats/FORMAT-hailo.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "hailo",
    "Hailo compiled model (.hef)",
    "A big-endian header, a protobuf describing the networks, then the compiled configuration words loaded onto the chip.",
    facts=["Magic in the first 4 bytes", "Header fields are big-endian", "Checksum over everything after the header", "Versions 0 to 3"],
)
f = d.file("model.hef", [
    P(1.6, "magic", "magic", "4 bytes"),
    P(1.8, "header", "version, size", "8 bytes"),
    P(2.4, "header", "version header", "sizes, checksum"),
    P(4, "meta", "HEF protobuf", "networks, layers"),
    P(1, "pad", "pad", "v3: to 4 KiB"),
    P(7, "code", "CCWS", "compiled config words"),
    P(2, "data", "external", "v3 resources"),
], ruler=["0", "4", "12", None, None, None, None, None])
d.closing("The compiled configuration is specific to the chip and is kept as raw bytes; the protobuf gives network names, shapes and quantization.")
d.save()
