"""Protocol Buffers wire format layout. Source: protobuf encoding; pparse lazy/protobuf (no FORMAT doc)."""

from layout import Layout, P

d = Layout(
    "protobuf",
    "Protocol Buffers message (binary)",
    "A list of fields with no header. Each field is a tag (field number and wire type) followed by its value; nested messages are length-prefixed.",
    facts=["No signature", "Numbers as varints (7 bits per byte)", "A schema names the fields", "Without one, fields are numbered"],
)
f = d.file("message.pb", [
    P(3, "meta", "field 1", "varint"),
    P(3, "meta", "field 2", "text"),
    P(6, "meta", "field 7", "nested message"),
    P(4, "data", "field 9", "bytes"),
    P(2, "more", "more fields"),
])
d.zoom(f, 2, "A length-delimited field", [
    P(2.4, "header", "tag", "(7 << 3) | 2"),
    P(2, "header", "length", "varint"),
    P(7, "meta", "value", "another message, text or bytes"),
])
d.closing("The length lets pparse step over a large value, such as a weight tensor, without reading it.")
d.save()
