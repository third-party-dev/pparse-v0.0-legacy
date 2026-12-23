"""joblib layout. Source: docs/formats/FORMAT-joblib.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "joblib",
    "joblib file (.joblib, .pkl)",
    "A Python pickle in which each NumPy array is replaced by a small description, followed right away by the array's raw bytes, aligned to 16.",
    facts=["A pickle stream", "Often compressed (zlib, gzip, lzma, ...)", "Arrays aligned to 16 bytes since 1.2", "Common for scikit-learn models"],
)
f = d.file("model.joblib", [
    P(4, "meta", "pickle opcodes", "objects"),
    P(2.6, "meta", "array wrapper", "shape, dtype, order"),
    P(1.2, "pad", "pad", "0xFF"),
    P(4, "data", "array bytes"),
    P(3, "meta", "pickle opcodes", "continues"),
    P(2, "more", "more arrays"),
])
d.zoom(f, 2, "The padding before an array", [
    P(2, "header", "count n", "1 byte"),
    P(4, "pad", "n bytes of FF", "1 to 16"),
])
d.closing("The array's size comes from its shape and type in the wrapper; reading continues with the next pickle opcode after it.")
d.save()
