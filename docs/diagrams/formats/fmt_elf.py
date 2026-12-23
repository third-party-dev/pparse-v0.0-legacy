"""ELF layout. Source: docs/formats/FORMAT-elf.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "elf",
    "ELF executable or shared library (.so, .o, executable)",
    "A fixed header points to two tables: program headers (what to load into memory) and section headers (named parts such as code and symbols).",
    facts=["Signature \\x7fELF", "32- or 64-bit", "Little- or big-endian, stated in byte 5", "Section table is optional"],
)
f = d.file("libmodel.so", [
    P(1.6, "header", "ELF header", "64 bytes"),
    P(2.4, "index", "program headers", "11 × 56 bytes"),
    P(1.6, "meta", "symbols", ".dynsym, .dynstr"),
    P(4, "code", ".text", "machine code"),
    P(1, "pad", "gap"),
    P(3, "data", ".rodata, .data", "constants"),
    P(1.6, "meta", "other sections"),
    P(2.4, "index", "section headers", "26 × 64 bytes"),
], ruler=["0", "64", None, None, None, None, None, "13,576", None])
d.link(f, 0, f, 1, "")
d.link(f, 0, f, 7, "offsets")
d.zoom(f, 0, "The ELF header", [
    P(1.6, "magic", "\\x7fELF"),
    P(2, "header", "class, order", "32/64, LE/BE"),
    P(2, "header", "type, machine", "x86-64, ARM, ..."),
    P(1.6, "header", "entry"),
    P(2.4, "index", "table offsets", "program, section"),
    P(2.4, "header", "table sizes", "count, entry size"),
], ruler=["0", "4", "16", "24", "32", "48", "64"])
d.closing("Offsets on the ruler are from a small 64-bit sample. Model files often hide inside sections of an ELF; pparse can open them from there.")
d.save()
