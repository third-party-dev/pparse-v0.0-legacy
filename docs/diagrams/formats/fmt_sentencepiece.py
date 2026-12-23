"""SentencePiece model layout. Source: docs/formats/FORMAT-sentencepiece.md (File map, Structures)."""

from layout import Layout, P

d = Layout(
    "sentencepiece",
    "SentencePiece tokenizer (.model)",
    "One protobuf message: the vocabulary (one entry per token, in id order), the training settings, then the text normalization rules.",
    facts=["No signature: protobuf from byte 0", "A token's id is its position", "Normalization table is a compiled trie"],
)
f = d.file("tokenizer.model", [
    P(7, "meta", "pieces", "token, score, type"),
    P(2, "meta", "trainer_spec", "vocab size, model type"),
    P(1.4, "header", "name"),
    P(4, "opaque", "charsmap", "trie + strings"),
    P(1.6, "meta", "flags"),
    P(2, "meta", "self test", "optional"),
])
d.zoom(f, 0, "One piece", [
    P(4, "meta", "piece", "text, e.g. ▁the"),
    P(3, "data", "score", "float"),
    P(3, "meta", "type", "NORMAL, CONTROL, ..."),
])
d.zoom(f, 3, "The precompiled character map", [
    P(1.8, "header", "trie size", "4 bytes"),
    P(6, "opaque", "trie", "177,152 bytes in samples"),
    P(3, "opaque", "strings", "NUL-terminated"),
])
d.closing("The character map is kept as raw bytes; its size fields are checked so its parts can be found.")
d.save()
