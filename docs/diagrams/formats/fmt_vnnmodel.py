"""vnnmodel layout. Source: docs/formats/FORMAT-vnnmodel.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "vnnmodel",
    "VN model (.vnnmodel)",
    "A signature and module name, the list of networks, each network with its layers and inline weights, the names again, then 8 targets per network.",
    facts=["Starts with 2F 4E 00 00", "Little-endian", "Strings: 8-byte length + bytes", "No padding or checksum"],
)
f = d.file("model.vnnmodel", [
    P(1.4, "magic", "2F 4E", "4 bytes"),
    P(2, "meta", "module", "name, versions"),
    P(2, "meta", "network names"),
    P(5, "data", "networks", "layers with weights"),
    P(2, "meta", "network names", "again"),
    P(5, "code", "targets", "8 per network, kernels"),
])
d.zoom(f, 3, "One network", [
    P(2, "meta", "outputs"),
    P(2.4, "meta", "extra info", "size, version"),
    P(2, "meta", "time info", "date, device"),
    P(2, "meta", "layer names", "+ codes"),
    P(5, "data", "layers", "settings, half-float weights"),
])
d.closing("Names and codes are stored twice, which helped confirm where each part ends.")
d.save()
