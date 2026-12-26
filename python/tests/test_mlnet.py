"""The streams of ML.NET's model files: against the current pparse, the archive, and damaged files."""

import struct
import unittest

from tests.old import asked
from tests.test_chips import Chips, data
from tests.test_exports import damage, there
from tests.test_formats import both, opened

KEYS = ("chain", "copy", "linear", "sparse", "legacy", "multiclass", "forest", "tweedie", "affine", "affine_sparse", "normalizer", "pixels", "scaler", "loader", "onnx", "terms", "concat", "termxf", "predict")
MODELS = there("mlnet", *(k + ".key" for k in KEYS))
VIEWS = there("mlnet", "schema.idv", "data.idv")
OLD = """
def ask(p):
    from thirdparty.pparse.view.mlnet import Mlnet
    r = Mlnet().open_fpath(p).root_node()._value
    out = {"format": r["format"], "header": r["header"], "metadata": r["metadata"], "regions": [[g["kind"], g["offset"], g["length"]] for g in r["regions"]]}
    if r["format"] == "model":
        b = dict(r["body"].value)
        out["strings"] = r["strings"]
        # A sparse layout's indices and row starts are in the weights' record; here they are tensors beside it.
        ts = [x for t in b.pop("tensors") for x in [t] + [t[k] for k in ("indices", "row_starts") if isinstance(t.get(k), dict)]]
        out["tensors"] = sorted([t["name"], t["offset"], t["nbytes"], t["shape"], t["type"]] for t in ts)
        b.pop("regions")
        out["body"] = b
    else:
        out["columns"] = [{k: v for k, v in c.items() if k not in ("metadata", "issues")} | {"metadata": sorted(c.get("metadata", {}))} for c in r["columns"]]
    return out
"""


def kids(parts, kind):
    return [p for p in parts if p[0] == kind]


class Mlnet(Chips):
    def test_models_against_the_current_pparse(self):
        for path, old in zip(MODELS, asked(self, OLD, *MODELS)):
            root, parts = self.whole(path, "mlnet")
            self.assertEqual((root["format"], root["header"]), (old["format"], old["header"]), path)
            self.assertEqual(root.get("assembly"), old["metadata"].get("assembly"), path)
            strings = kids(parts, "strings")
            self.assertEqual([s[1]["text"] for s in strings[0][3]] if strings else [], old["strings"], path)
            (reserved,) = kids(parts, "reserved")
            self.assertEqual([reserved[1]["kind"], *reserved[2]], old["regions"][0], path)
            (body,) = kids(parts, "body")
            value, inside = body[1], body[3]
            tensors = [[t[1]["name"], *t[2], t[1]["shape"], t[1]["dtype"]] for t in kids(inside, "tensor")]
            for tree in kids(inside, "tree"):
                tensors += [["tree_%d/%s" % (tree[1]["index"], t[1]["name"]), *t[2], t[1]["shape"], t[1]["dtype"]] for t in tree[3]]
            self.assertEqual(sorted(tensors), old["tensors"], path)
            want = dict(old["body"])
            if "trees" in want:
                self.assertEqual([t[1] for t in kids(inside, "tree")], want.pop("trees"), path)
                self.assertEqual(kids(inside, "ensemble")[0][1], want.pop("attributes"), path)
            for key, expected in want.items():
                self.assertEqual(value.get(key, [] if key in ("inputs", "outputs") else {} if key == "attributes" else None), expected, (path, key))
            opaque = [["opaque", *o[2]] for o in kids(inside, "opaque")]
            self.assertEqual(opaque, [g for g in old["regions"][1:] if g[0] == "opaque"], path)

    def test_views_against_the_current_pparse(self):
        for path, old in zip(VIEWS, asked(self, OLD, *VIEWS)):
            root, parts = self.whole(path, "mlnet")
            self.assertEqual((root["format"], root["header"], root["metadata"]), (old["format"], old["header"], old["metadata"]), path)
            columns = []
            for c in kids(parts, "column"):
                v = dict(c[1])
                (lookup,) = kids(c[3], "lookup")
                v["blocks"] = [[b[2][0], b[2][1], b[1]["inflated"]] for b in lookup[3]]
                meta = kids(c[3], "metadata")
                v["metadata"] = sorted(i[1]["kind"] for i in meta[0][3]) if meta else []
                columns.append(v)
            self.assertEqual(columns, old["columns"], path)

    def test_values_of_a_data_view(self):
        """The values of the blocks and the metadata items, as the old pparse decodes them (its test_idv_blocks_decode_by_codec)."""
        r, n = opened(VIEWS[1], "ns+mlnet:")
        st = r.store

        def plain(x):
            kind, kids = st.kind_of(x), st.children(x)
            if kind == "array":
                return [plain(c) for c in kids]
            if kind == "object":
                return {st.node(m).value: plain(st.children(m)[0]) for m in kids}
            v = st.node(x).value
            if kind == "float":
                return struct.unpack(">f" if v.width == 32 else ">d", v.bits.to_bytes(v.width // 8, "big"))[0]
            return v

        rows, meta = {}, {}
        for c in st.children(n):
            if st.kind_of(c) != "column":
                continue
            name = dict(st.node(c).value.pairs)["name"]
            for part in st.children(c):
                if st.kind_of(part) == "lookup":
                    rows[name] = [v for b in st.children(part) for v in plain(st.children(b)[0])]
                elif st.kind_of(part) == "metadata":
                    meta[name] = {dict(st.node(i).value.pairs)["kind"]: plain(st.children(i)[0]) for i in st.children(part)}
        self.assertEqual(rows["score"], [1.5, -2.0, 0.25, 4.0, 8.0])  # two blocks of 3 and 2 rows
        self.assertEqual(rows["label"], ["caf\u00e9", None, "", "\U0001f600x", "z"])  # boundaries count UTF-16 units
        self.assertEqual(rows["flag"], [True, False, True, True, False])
        self.assertEqual(rows["old"], [True, None, False, True, None])
        self.assertEqual(rows["features"][:2], [[1.0, 2.0, 3.0], {"length": 3, "indices": [1], "values": [9.0]}])
        self.assertEqual(rows["features"][3], {"length": 3, "indices": [], "values": []})
        self.assertEqual(rows["ragged"], [[1], [2, 3], [], {"length": 4, "indices": [3], "values": [7]}, [5, 6, 7]])
        self.assertEqual(rows["key"], [0, 1, 9, 3, 10])
        self.assertEqual(rows["when"][1], {"ticks": 2, "offset_minutes": 60})
        self.assertEqual(meta, {"score": {"IsNormalized": True}, "features": {"SlotNames": ["a", "b", "c"], "CategoricalSlotRanges": [0, 2]}})
        # A block that does not inflate is an error of its values only.
        c = bytearray(data(VIEWS[1]))
        c[346:350] = b"\xff" * 4  # the zlib header of label's block
        self.assertEqual(self.message(bytes(c), "mlnet"), "the block does not inflate")

    def test_the_archive(self):
        """The members of an archive are opened by their own parser: the streams, the schema and the ONNX side stream."""
        path = there("mlnet", "model.zip")[0]
        for member, ns, kind in (("TransformerChain\\\\Model.key", "mlnet", "model"), ("Schema", "mlnet", "idv"), ("OnnxModel", "mlnet", "embedded")):
            r, n = opened(path, "ns+zip:/" + member.replace("\\\\", "%5C") + "#ns+%s:" % ns)
            self.assertEqual(r.store.node(n).value["format"] if hasattr(r.store.node(n).value, "get") else dict(r.store.node(n).value.pairs)["format"], kind, member)

    def test_small_components(self):
        """Bodies by the public sources of ML.NET; one with a byte too many or too few stays bytes (yannt-ixrw)."""
        i, q, f, d = (lambda *v, c=c: struct.pack("<%d%s" % (len(v), c), *v) for c in "iqfd")
        pair = i(1, 0, 1)
        s = lambda text: i(len(text)) + text.encode("utf-16-le")  # noqa: E731
        col = {"output": "a", "inputs": ["b"]}
        cases = [
            ("PlattCaliExec", 0x10001, d(-1.5, 0.25), {"attributes": {"slope": -1.5, "offset": 0.25}}),
            ("NaiveCaliExec", 0x10001, i(4) + f(0.5, 1) + i(2) + f(0.25, 0.75), {"attributes": {"bin_size": 0.5, "minimum": 1.0}}),
            ("KeyToVectorTransform", 0x10002, pair + b"\1", {"columns": [dict(col, count_vector=True)]}),
            ("KeyToVectorTransform", 0x10001, i(4) + pair + b"\0", {"columns": [dict(col, count_vector=False)]}),
            ("TokenizeTextTransform", 0x10001, pair + s(" \u00e9"), {"columns": [dict(col, separators=" \u00e9")]}),
            ("CharToken", 0x10002, pair + b"\1\0", {"attributes": {"marker_characters": True, "separators_at_ends": False}}),
            ("ConvertTransform", 0x10004, pair + b"\x86" + q(9), {"columns": [dict(col, type="U32", key_count=9)]}),
            ("ConvertTransform", 0x10002, i(4) + pair + b"\x09", {"columns": [dict(col, type="F32")]}),
            ("SelectColumnsTransform", 0x10001, b"\1\0\1" + i(2, 1, 0), {"inputs": ["b", "a"], "attributes": {"keep": True, "keep_hidden": False, "ignore_missing": True}}),
            ("DropColumnsTransform", 0x10002, i(4) + b"\0" + i(1, 1), {"inputs": ["b"], "attributes": {"keep": False}}),
            ("ConcatTransform", 0x10002, i(4, 1, 0, 2, 1, 1, 1, 0, -1), {"columns": [{"output": "a", "inputs": ["b", "b"], "aliases": [None, "a"]}]}),
            ("ConcatTransform", 0x10001, i(4, 1, 0, 1, 1), {"columns": [{"output": "a", "inputs": ["b"], "aliases": [None]}]}),
            ("NgramHashTransform", 0x10003, i(1, 1, 1, 0, 2, 1, 16, 7) + b"\0\1\1", {"columns": [dict(col, ngram_length=2, skip_length=1, bits=16, seed=7, rehash_unigrams=False, ordered=True, all_lengths=True)]}),
            ("NgramHashTransform", 0x10002, i(4, 1, 0, 1, 1, 2, 1, 16, 7) + b"\0\1\1", {"columns": [dict(col, ngram_length=2, skip_length=1, bits=16, seed=7, rehash_unigrams=False, ordered=True, all_lengths=True)]}),
            ("NgramTransform", 0x10002, i(4) + pair + i(2, 0, 2) + b"\1\0" + i(2, 0, 1, 3) + b"\1\2\3" + i(1) + d(0.5), {"inputs": ["b"], "columns": [dict(col, ngram_length=2, skip_length=0, weighting="TF-IDF", lengths_with_terms=[True, False])]}),
            ("NgramTransform", 0x10003, pair + i(1, 0, 0) + b"\1" + i(1, 0, 1) + b"\1" + i(0), {"columns": [dict(col, ngram_length=1, skip_length=0, weighting="TF", lengths_with_terms=[True])]}),
            ("NormalizeTransform", 0x10003, i(4) + pair, {"columns": [col]}),
            ("TermLookupTransform", 0x10002, pair, {"columns": [col]}),
            ("PipeDataLoader", 0x10002, i(4, 1, 0, -1), {"attributes": {"transform_count": 1, "transforms": [{"tag": "a", "arguments": None}]}}),
            ("TextLoader", 0x1000B, i(4) + q(-1) + i(3, 5) + s("\t") + i(1, 0) + b"\x06\1\1" + q(0) + i(10, 1, 2, 4) + b"\1",
             {"outputs": ["a"], "columns": [{"output": "a", "type": "U32", "key_count": 10, "segments": [{"from": 2, "to": 4, "vector": True}]}], "attributes": {"maximum_rows": -1, "flags": 3, "input_size": 5, "separators": "\t"}}),
            ("TextLoader", 0x1000E, i(4) + q(7) + i(0, 0) + s(",") + b"\\." + i(1, 1) + b"\x09\0" + i(0), {"attributes": {"maximum_rows": 7, "flags": 0, "input_size": 0, "separators": ",", "escape": "\\", "decimal_marker": "."}}),
            ("LinearModelStats", 0x10002, i(2) + q(100) + f(1, 2) + f(0.5, 0.25) + i(2) + f(3) + b"\1" + i(1) + f(4), {"attributes": {"parameter_count": 2, "training_examples": 100, "deviance": 1.0, "null_deviance": 2.0}}),
        ]
        paths = []
        for loader, version, body, want in cases:
            for cut in (body, body + b"\0", body[:-1]):
                with self.subTest(loader, version=hex(version), size=len(cut) - len(body)):
                    path = self.file(self.model(loader, version, cut), "%s-%x-%d.key" % (loader, version, len(cut)))
                    paths.append(path)
                    _, parts = self.whole(path, "mlnet")
                    ((_, v, _, inside),) = kids(parts, "body")
                    if cut is not body:
                        self.assertEqual([p[0] for p in inside], ["opaque"])
                        continue
                    self.assertEqual(kids(inside, "opaque"), [])
                    self.assertEqual({k: v.get(k) for k in want}, want)
                    if loader == "NgramTransform":
                        got = [(t[1]["name"], t[1]["shape"], t[2][1], t[1]["column"]) for t in kids(inside, "tensor")]
                        self.assertEqual(got, [("ngram_starts", [3], 12, 0), ("ngram_terms", [3], 3, 0), ("inverse_document_frequencies", [1], 8, 0)] if version == 0x10002 else [("ngram_starts", [2], 8, 0), ("ngram_terms", [1], 1, 0)])
                    if loader == "LinearModelStats":
                        self.assertEqual([(t[1]["name"], t[1]["shape"], t[2][1]) for t in kids(inside, "tensor")], [("standard_errors", [2], 8), ("bias", [], 4), ("weights", [1], 4)])
        both(self, ["ns+mlnet:"], paths[::3], whole=True)

    def model(self, loader, version, body):
        """A stream with the strings ``a`` and ``b``."""
        table, chars = 256 + len(body), 256 + len(body) + 16
        tail = chars + 4
        head = b"ML\0MODEL" + struct.pack("<II6q", 0x10001, 0x10001, 256, len(body), table, 16, chars, 4) + b"SIGNATUR" + struct.pack("<II", version, version)
        head += loader.encode().ljust(24, b"\0") + bytes(24) + struct.pack("<2q", tail, tail + 8)
        return head.ljust(256, b"\0") + body + struct.pack("<2q", 2, 4) + "ab".encode("utf-16-le") + b"LEDOM\0LM"

    def test_damaged(self):
        for path in MODELS + VIEWS:
            damage(self, path, "ns+mlnet:", 3)
        b = data(MODELS[1])
        c = bytearray(b)
        struct.pack_into("<i", c, 12, 7)
        self.assertEqual(self.message(bytes(c), "mlnet"), "the header is not that of a model")
        c = bytearray(b)
        struct.pack_into("<q", c, 268, 99)
        self.assertEqual(self.message(bytes(c), "mlnet"), "a string ends before it begins or after the table")
        self.assertEqual(self.message(b[:-1] + b"X", "mlnet"), "the model does not end as one")
        c = bytearray(b)
        struct.pack_into("<i", c, 260, 5)
        self.assertEqual(self.message(bytes(c), "mlnet"), "a name is not in the table of strings")
        c = bytearray(data(MODELS[2]))
        struct.pack_into("<i", c, 256, 8)
        self.assertEqual(self.message(bytes(c), "mlnet"), "the floats of a linear model are not of 4 bytes")
        c = bytearray(data(MODELS[8]))
        struct.pack_into("<i", c, 268, 2)
        self.assertEqual(self.message(bytes(c), "mlnet"), "an affine normalizer does not have a scale for each feature")
        v = data(VIEWS[0])
        self.assertEqual(self.message(v[:-1] + b"X", "mlnet"), "the data view does not end as one")
        self.assertEqual(self.message(v[:8] + struct.pack("<Q", 1) + v[16:], "mlnet"), "the header is not that of a data view")
        self.assertEqual(self.message(b[:200], "mlnet", "truncated"), "the file ends before what the stream says")

    def test_both_hosts(self):
        both(self, ["ns+mlnet:"], MODELS + VIEWS, whole=True)


if __name__ == "__main__":
    unittest.main()
