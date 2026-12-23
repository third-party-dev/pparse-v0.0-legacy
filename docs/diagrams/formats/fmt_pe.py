"""Portable Executable layout. Source: docs/formats/FORMAT-pe.md (File map and structures)."""

from layout import Layout, P

d = Layout(
    "pe",
    "Windows executable or DLL (Portable Executable)",
    "An old DOS header that points to the PE header, a section table, then the sections' bytes; a signature certificate may sit at the end.",
    facts=["Starts with MZ", "PE\\0\\0 at the offset stored at 0x3C", "Little-endian", "32-bit (PE32) or 64-bit (PE32+)"],
)
f = d.file("model.dll", [
    P(1.6, "header", "DOS header", "MZ"),
    P(1.4, "opaque", "DOS stub"),
    P(1.4, "magic", "PE\\0\\0"),
    P(1.8, "header", "COFF header", "20 bytes"),
    P(2.4, "header", "optional header", "+ directories"),
    P(2, "index", "section table", "40 bytes each"),
    P(3, "code", ".text"),
    P(3, "data", ".rdata, .data"),
    P(1.8, "meta", "resources"),
    P(1.6, "opaque", "certificate"),
])
d.link(f, 0, f, 2, "offset at 0x3C")
d.zoom(f, 5, "One section entry", [
    P(2, "meta", "name", "8 bytes"),
    P(2.4, "header", "memory size", "and address"),
    P(2.4, "index", "file offset", "and size"),
    P(3, "header", "flags", "code, read, write"),
])
d.closing("Model files bundled into a program often sit in the resources or data sections.")
d.save()
