"""Huawei Ascend OM layout. Source: docs/formats/FORMAT-om.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "om",
    "Huawei Ascend offline model (.om)",
    "A 256-byte header, a partition table, then the partitions: the model description, the weights, the task list and compiled kernels.",
    facts=["Signature IMOD", "Little-endian", "Partition offsets count from the table's end", "Kernels are ELF files"],
)
f = d.file("model.om", [
    P(2, "header", "header", "256 bytes"),
    P(2.4, "index", "partition table", "type, offset, size"),
    P(3, "meta", "model def", "protobuf"),
    P(5, "data", "weights"),
    P(2.4, "meta", "task info", "protobuf"),
    P(4, "code", "kernels", "ELF files"),
], ruler=["0", "256", None, None, None, None, None])
d.zoom(f, 0, "The header (some fields)", [
    P(1.4, "magic", "IMOD"),
    P(1.6, "header", "header size"),
    P(1.4, "header", "version"),
    P(4, "header", "checksum", "64 bytes"),
    P(1.6, "header", "length"),
    P(2, "header", "flags", "encrypt, type"),
    P(3, "header", "name, platform, ..."),
], ruler=["0x00", "0x04", "0x08", "0x0C", "0x4C", "0x50", None, "0x100"])
d.zoom(f, 5, "One kernel record", [
    P(2.4, "magic", "5D776EFD", "marker"),
    P(2, "header", "name length"),
    P(2, "header", "binary length"),
    P(2, "meta", "name"),
    P(5, "nested", "ELF binary"),
])
d.closing("pparse opens the protobuf partitions with its protobuf parser and each kernel with its ELF parser.")
d.save()
