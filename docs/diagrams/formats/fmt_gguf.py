"""GGUF (llama.cpp) file layout. Source: docs/formats/FORMAT-gguf.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "gguf",
    "GGUF model file (.gguf)",
    "One file: a short header, a list of settings, a list of tensors, then all the weights, each aligned.",
    facts=["Starts with the 4 bytes GGUF", "Version 1, 2 or 3", "Little-endian (big-endian also exists)",
           "Alignment: 32 bytes unless a setting says otherwise"],
)
f = d.file("model.gguf", [
    P(1.2, "magic", "GGUF", "4 bytes"),
    P(2.2, "header", "header", "version, counts"),
    P(4, "meta", "settings", "key = value pairs"),
    P(3.6, "index", "tensor list", "name, shape, type, offset"),
    P(0.8, "pad", "padding", "to alignment"),
    P(7, "data", "tensor data", "weights, one after another"),
])
d.zoom(f, 1, "Inside the header (24 bytes after the signature)", [
    P(1, "header", "version", "4 bytes"),
    P(2, "header", "tensor count", "8 bytes"),
    P(2, "header", "settings count", "8 bytes"),
], ruler=["4", "8", "16", "24"])
d.zoom(f, 2, "Each setting", [
    P(2, "meta", "key length", "8 bytes"),
    P(3, "meta", "key", "text, e.g. general.name"),
    P(1.6, "meta", "value type", "4 bytes"),
    P(3.4, "meta", "value", "number, text or list"),
])
t = d.zoom(f, 3, "Each tensor entry", [
    P(3, "index", "name", "length + text"),
    P(1.4, "index", "dims", "how many"),
    P(2.4, "index", "shape", "one number per dim"),
    P(1.6, "index", "type", "F32, Q4_0, ..."),
    P(2.4, "index", "offset", "into tensor data"),
])
d.zoom(f, 5, "Inside the tensor data", [
    P(3, "data", "token_embd.weight"),
    P(0.5, "pad", "pad"),
    P(2.4, "data", "blk.0.attn_q"),
    P(0.5, "pad", "pad"),
    P(2.4, "data", "blk.0.attn_k"),
    P(0.5, "pad", "pad"),
    P(2, "more", "more tensors"),
])
d.closing("pparse reads the header and both lists up front; each tensor's bytes are found from its offset and read only when asked for.")
d.save()
