"""TFRecord layout. Source: docs/formats/FORMAT-tfrecord.md (Structures, File map)."""

from layout import Layout, P

d = Layout(
    "tfrecord",
    "TFRecord file (.tfrecord)",
    "Records back to back. Each has a length, a check of the length, the payload, and a check of the payload. No header, no index.",
    facts=["No signature", "Little-endian", "Masked CRC32C checks", "Payload is usually a tf.Example"],
)
f = d.file("data.tfrecord", [
    P(4, "data", "record 1"),
    P(4, "data", "record 2"),
    P(2, "more", "more records"),
], ruler=["0", "31", "63", None])
d.zoom(f, 0, "One record", [
    P(2, "header", "length n", "8 bytes"),
    P(2, "header", "length CRC", "4 bytes"),
    P(6, "data", "payload", "n bytes"),
    P(2, "header", "payload CRC", "4 bytes"),
], ruler=["0", "8", "12", "12 + n", "16 + n"])
d.closing("The next record starts 16 bytes after the payload's length, so records can be skipped without reading them.")
d.save()
