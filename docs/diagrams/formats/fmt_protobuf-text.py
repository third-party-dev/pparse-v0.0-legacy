"""Protocol Buffers text format layout. Source: docs/formats/FORMAT-protobuf-text.md."""

from layout import Layout, P

d = Layout(
    "protobuf-text",
    "Protocol Buffers text format (.pbtxt, .prototxt)",
    "A readable form of a protobuf message: lines of name: value, with nested messages in braces. Used for Caffe networks and TensorFlow graphs.",
    facts=["Plain text", "Field names, not numbers", "Nested messages in { }", "Comments start with #"],
)
f = d.file("deploy.prototxt", [
    P(2.4, "meta", "name: \"Net\""),
    P(3, "meta", "input fields", "input, input_shape"),
    P(4, "meta", "layer { ... }"),
    P(4, "meta", "layer { ... }"),
    P(2, "more", "more layers"),
])
d.zoom(f, 2, "One nested message", [
    P(2.4, "meta", "name: \"conv1\""),
    P(3, "meta", "type: \"Convolution\""),
    P(2.4, "meta", "bottom, top", "connections"),
    P(4, "meta", "convolution_param { ... }", "nested"),
])
d.closing("pparse reads the text with the message's schema, so it knows that 'layer' repeats and what each field means.")
d.save()
