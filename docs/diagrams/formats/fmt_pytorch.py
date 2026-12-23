"""PyTorch checkpoint layout. Source: docs/formats/FORMAT-pytorch.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "pytorch",
    "PyTorch checkpoint (.pt, .pth, .bin)",
    "Since PyTorch 1.6 a zip: a pickle describes the objects, and each tensor's values are a separate stored member.",
    facts=["A zip archive (starts with PK)", "Members are stored, not compressed", "Pickle names storages by key",
           "Older files: a run of pickles"],
)
f = d.file("model.pt", [
    P(1.2, "index", "entry", "zip header"),
    P(3, "meta", "data.pkl", "the objects, as a pickle"),
    P(1.2, "index", "entry"),
    P(3, "data", "data/0", "storage 0"),
    P(1.2, "index", "entry"),
    P(3, "data", "data/1", "storage 1"),
    P(1.6, "more", "more storages"),
    P(2, "meta", "version, byteorder"),
    P(2.2, "index", "zip directory"),
])
d.zoom(f, 1, "What the pickle says about one tensor", [
    P(2.4, "index", "storage key", "'0' = member data/0"),
    P(2.4, "meta", "storage type", "FloatStorage"),
    P(2, "meta", "offset", "into the storage"),
    P(2, "meta", "size", "shape"),
    P(2, "meta", "stride"),
])
d.link(f, 1, f, 3, "key '0'")
d.file("model.pt (legacy, before 1.6)", [
    P(2, "meta", "pickle 1", "magic number"),
    P(1.6, "meta", "pickle 2", "1001"),
    P(2.2, "meta", "pickle 3", "system info"),
    P(3, "meta", "pickle 4", "the objects"),
    P(2.2, "index", "pickle 5", "storage keys"),
    P(4, "data", "storages", "count, then values"),
], note="the older layout")
d.closing("pparse reads data.pkl without running it, then points each tensor at its storage member.")
d.save()
