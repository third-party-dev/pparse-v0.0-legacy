"""CUDA fatbinary layout. Source: docs/formats/FORMAT-cuda-fatbin.md (File map and structures)."""

from layout import Layout, P

d = Layout(
    "cuda-fatbin",
    "CUDA fatbinary (.fatbin)",
    "A small bundle header, then entries one after another: each entry is GPU code (PTX text or a CUBIN) for one GPU architecture.",
    facts=["Magic at byte 0", "Little-endian", "Entries may be compressed", "Often found inside an executable"],
)
f = d.file("kernels.fatbin", [
    P(1.6, "magic", "magic", "4 bytes"),
    P(1.6, "header", "version, len", "4 bytes"),
    P(1.6, "header", "entries size", "8 bytes"),
    P(1.6, "header", "entry header"),
    P(4, "code", "CUBIN", "sm_75"),
    P(1.6, "header", "entry header"),
    P(4, "code", "PTX", "text"),
    P(1.6, "more", "more entries"),
], ruler=["0", "4", "8", "16", None, None, None, None, None])
d.zoom(f, 3, "An entry header", [
    P(1.8, "header", "kind", "1 PTX, 2 CUBIN"),
    P(1.6, "header", "version"),
    P(2, "header", "header length"),
    P(2.4, "header", "payload length", "padded"),
    P(2, "header", "architecture", "e.g. 75"),
    P(2, "header", "flags", "compressed?"),
])
d.closing("A CUBIN is an ELF file; pparse opens it with its ELF parser once it is decompressed.")
d.save()
