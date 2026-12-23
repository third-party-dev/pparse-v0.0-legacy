"""NVIDIA TensorRT engine layout. Source: docs/formats/FORMAT-tensorrt.md (File map and structures)."""

from layout import Layout, P

d = Layout(
    "tensorrt",
    "TensorRT engine (.engine, .plan, .trt)",
    "A 32-byte header, a small directory of sections, then the sections (engine, weights, embedded library), each aligned to 8, and an end marker.",
    facts=["Signature ftrt", "Little-endian", "Ends with the complement of ftrt", "Sections are mostly undocumented"],
)
f = d.file("model.engine", [
    P(1.2, "magic", "ftrt"),
    P(1.4, "header", "revision"),
    P(1.6, "header", "sections"),
    P(1.4, "header", "size"),
    P(2, "header", "version, tag"),
    P(2.4, "index", "directory", "24 bytes each"),
    P(3, "nested", "NAEL", "a Windows library"),
    P(4, "opaque", "NGNE", "engine"),
    P(3, "data", "THGW", "weights"),
    P(1.2, "magic", "end", "99 8B 8D 8B"),
], ruler=["0", "4", "8", "16", "24", "32", None, None, None, None, None])
d.zoom(f, 5, "One directory entry", [
    P(1.6, "magic", "tag", "e.g. NGNE"),
    P(1.6, "pad", "zero"),
    P(3, "index", "offset", "8 bytes"),
    P(3, "index", "length", "8 bytes"),
])
d.closing("The engine itself is compiled for one GPU and is kept as raw bytes; the embedded library is opened as a PE file.")
d.save()
