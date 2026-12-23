"""Mach-O layout. Source: docs/formats/FORMAT-macho.md (File map and structures)."""

from layout import Layout, P

d = Layout(
    "macho",
    "Mach-O executable or library (macOS, iOS)",
    "A header, a list of load commands describing segments and tables, then the segments' bytes. A universal file bundles one such file per processor.",
    facts=["Magic FEEDFACE / FEEDFACF (or CAFEBABE: universal)", "32- or 64-bit", "Load commands give file offsets"],
)
f = d.file("libmodel.dylib", [
    P(1.6, "header", "header", "28 or 32 bytes"),
    P(3, "index", "load commands", "segments, symbols, ..."),
    P(4, "code", "__TEXT", "code, constants"),
    P(3, "data", "__DATA", "variables"),
    P(2.4, "meta", "__LINKEDIT", "symbols, strings"),
    P(2, "opaque", "signature", "code signing"),
])
d.link(f, 1, f, 2, "")
d.link(f, 1, f, 4, "offsets")
d.zoom(f, 1, "One segment command", [
    P(1.6, "header", "command, size"),
    P(1.6, "meta", "name", "__TEXT"),
    P(2.4, "header", "memory address", "and size"),
    P(2.4, "index", "file offset", "and size"),
    P(3, "index", "sections", "name, offset, size"),
])
d.file("universal binary", [
    P(1.6, "header", "fat header"),
    P(2.4, "index", "architectures", "CPU, offset, size"),
    P(5, "nested", "arm64 Mach-O"),
    P(5, "nested", "x86_64 Mach-O"),
], note="several processors in one file")
d.closing("Sections and segments say where their bytes are; zero-filled sections take no space in the file.")
d.save()
