"""safetensors file layout. Source: docs/formats/FORMAT-safetensors.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "safetensors",
    "safetensors (.safetensors)",
    "An 8-byte length, a JSON description of every tensor, then the tensors' bytes packed back to back.",
    facts=["No signature: the first 8 bytes are a length", "Little-endian", "Header is UTF-8 JSON",
           "Tensor offsets count from the end of the header"],
)
f = d.file("model.safetensors", [
    P(1.6, "header", "length N", "8 bytes"),
    P(5, "meta", "JSON header", "names, types, shapes, offsets"),
    P(0.9, "pad", "spaces", "to 8 bytes"),
    P(9, "data", "tensor data", "C order, no gaps"),
])
d.zoom(f, 1, "One entry of the JSON header", [
    P(3, "meta", "tensor name", '"layer1.weight"'),
    P(2, "meta", "dtype", '"F16"'),
    P(2.4, "meta", "shape", "[64, 128]"),
    P(3.6, "meta", "data_offsets", "[begin, end] in the data"),
    P(3, "meta", "__metadata__", "optional text pairs"),
])
d.zoom(f, 3, "Inside the tensor data: each tensor where its offsets say", [
    P(3, "data", "layer1.weight", "bytes 0 to 16,384"),
    P(1.6, "data", "layer1.bias", "next 128 bytes"),
    P(3, "data", "layer2.weight"),
    P(2, "more", "more tensors"),
])
d.closing("The JSON is read first; it gives every tensor's place, so any tensor can be read without touching the others.")
d.save()
