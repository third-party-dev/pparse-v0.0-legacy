"""Lua Torch7 layout. Source: docs/formats/FORMAT-torch.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "torch",
    "Lua Torch7 model (.t7)",
    "One serialized value: a tag number says what follows (number, string, table, torch object). Objects seen before are referenced by index.",
    facts=["No signature, no header", "Tags are 4-byte integers", "Tensors point to Storage objects", "An ASCII variant also exists"],
)
f = d.file("model.t7", [
    P(1.4, "header", "tag 4", "object"),
    P(1.4, "header", "index"),
    P(2.4, "meta", "class name", "nn.Sequential"),
    P(3, "meta", "table", "its fields"),
    P(5, "data", "tensors and storages"),
    P(2, "more", "more"),
])
t = d.zoom(f, 4, "A tensor, then its storage", [
    P(1.6, "header", "dims"),
    P(2, "header", "sizes"),
    P(2, "header", "strides"),
    P(1.6, "header", "offset"),
    P(2.4, "index", "storage", "object or reference"),
    P(1.6, "header", "count"),
    P(5, "data", "raw elements"),
])
d.closing("Several tensors can share one storage: later ones refer to it by index instead of repeating the bytes.")
d.save()
