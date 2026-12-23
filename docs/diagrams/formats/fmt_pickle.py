"""Python pickle layout. Source: pickletools; pparse lazy/pickle (no FORMAT doc)."""

from layout import Layout, P

d = Layout(
    "pickle",
    "Python pickle (.pkl, data.pkl)",
    "A program for a tiny stack machine: one-byte opcodes that push values, build objects and store them, ending with STOP.",
    facts=["Protocol 2+ starts with 80 and a version", "Opcodes are single bytes", "Protocol 4+ groups opcodes in frames", "pparse never runs it"],
)
f = d.file("data.pkl", [
    P(1.4, "header", "PROTO", "80 04"),
    P(1.8, "header", "FRAME", "length"),
    P(2.4, "meta", "GLOBAL", "class name"),
    P(2.4, "meta", "values", "ints, strings, tuples"),
    P(1.8, "meta", "REDUCE", "call"),
    P(3, "data", "BINBYTES", "raw bytes"),
    P(1.6, "more", "more opcodes"),
    P(1.2, "header", "STOP", "."),
])
d.zoom(f, 5, "An opcode with data", [
    P(2, "header", "opcode", "1 byte"),
    P(2, "header", "length", "4 or 8 bytes"),
    P(7, "data", "payload"),
])
d.closing("pparse replays the opcodes in its own safe machine: classes are recorded by name and never imported.")
d.save()
