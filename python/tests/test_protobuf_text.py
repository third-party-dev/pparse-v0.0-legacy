"""Protobuf's text format against the reader of the current pparse (read only, in its own process) and against the binary form of the same
models; what is damaged; and what the probe says."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

from tests.test_formats import both, errors, nodes, opened
from tests.test_tflite import OLD
from tests.test_truncation import FIXTURES
from thirdparty.pparse.cbor import EncodedText, Span

OLD_SCRIPT = """
import json, sys
from thirdparty.pparse.view.protobuf_text import ProtobufText
def plain(x):
    if isinstance(x, bytes): return {"hex": x.hex()}
    if isinstance(x, dict): return {k: plain(v) for k, v in x.items()}
    return [plain(v) for v in x] if isinstance(x, list) else x
print(json.dumps([plain(ProtobufText(tolerant=False).open_fpath(p).to_python()) for p in sys.argv[1:]]))
"""
MODELS = ("caffe.prototxt", "caffe2/predict_net.pbtxt")
EVERY = r"""[proto.ext]: "mix" '\a\b\f\n\r\t\v\?\\\'\xFF\1234\0'  # Between parts.
  "\u2615\U0001F600"
any { [type.googleapis.com / prefix # across
  / example.Payload] { flag: true } }
items [ {}, <> ]; empty []
number: [12, 034, 0X80, - # sign
  1., .5F, 2e+3, 4f, -inf, NaN, VALUE_10]
"""


def same(test, old, value, kind):
    """The records of the current parser as a value of the tree."""
    if kind == "message":
        test.assertEqual([r["name"] for r in old], [k for k, _, _ in value])
        for r, (_, v, k) in zip(old, value):
            same(test, r["value"], v, r["kind"]) if r["kind"] in ("message", "list") else scalar(test, r, v, k)
    else:
        test.assertEqual(len(old), len(value))
        for r, (v, k) in zip(old, value):
            same(test, r["value"], v, r["kind"]) if r["kind"] == "message" else scalar(test, r, v, k)


def scalar(test, r, value, kind):
    text = r["value"]
    if r["kind"] == "integer":
        digits = text.lstrip("-")
        n = int(digits, 8) if len(digits) > 1 and digits.isdigit() and digits[0] == "0" else int(digits, 0)
        test.assertEqual((kind, value), ("int", -n if text[0] == "-" else n))
    elif r["kind"] == "float":
        test.assertEqual((kind, float(value)), ("float", float(text.rstrip("fF"))))
    elif r["kind"] == "identifier":
        test.assertEqual((kind, value), ("identifier", text))
    else:
        test.assertEqual(value.encode() if isinstance(value, str) else value, bytes.fromhex(text["hex"]))


def tree(r, n):
    """(member, value, kind) of an object, (value, kind) of an array, or the value."""
    v = r.store.node(n)
    kids = r.store.children(n)
    if v.kind == "object":
        return [(r.store.node(m).value, *told(r, r.store.children(m)[0])) for m in kids]
    if v.kind == "vector":
        return [number(x) for x in v.value]
    return [told(r, k) for k in kids] if v.kind == "array" else number(v.value)


def number(x):
    return x.value if type(x).__name__ == "Float" else x


def told(r, n):
    return tree(r, n), r.store.node(n).kind


def named(x, kind):
    """The same without an order of the fields."""
    if kind == "object":
        return {k: named(v, t) for k, v, t in x}
    return [named(v, t) for v, t in x] if kind == "array" else x


class ProtobufText(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = d.name

    def file(self, data, name="a.pbtxt"):
        path = os.path.join(self.dir, name)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def of(self, data, part="ns+protobuf:"):
        r, root = opened(self.file(data), part)
        (top,) = r.store.children(root)
        return r, tree(r, top), errors(r, root) + [e for _, es in nodes(r, root, None) for e in es]

    def test_against_the_current_reader(self):
        paths = [os.path.join(FIXTURES, f) for f in ("config.pbtxt", *MODELS)] + [self.file(EVERY.encode()), self.file(b"\xef\xbb\xbfa: 1", "b.pbtxt"), self.file(b"# only this", "c.pbtxt")]
        old = subprocess.run([sys.executable, "-P", "-c", OLD_SCRIPT, *paths], capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=OLD))
        if old.returncode:
            self.skipTest("the current pparse cannot run here: " + old.stderr.strip().split("\n")[-1])
        for path, records in zip(paths[:-1], json.loads(old.stdout)):
            with self.subTest(os.path.basename(path)):
                r, root = opened(path, "ns+protobuf:")
                self.assertEqual(errors(r, root), [])
                same(self, records, tree(r, r.store.children(root)[0]), "message")
        both(self, ["ns+protobuf:"], paths[:-1], whole=True)

    def test_text_and_binary_have_the_same_tree(self):
        text, data = (os.path.join(FIXTURES, "caffe2", "predict_net" + e) for e in (".pbtxt", ".pb"))
        trees = []
        for path in (text, data):
            r, root = opened(path, "ns+caffe2:")
            self.assertEqual(errors(r, root), [])
            trees.append(named(*told(r, r.store.children(root)[0])))
        self.assertEqual(*trees)
        self.assertEqual(trees[0]["op"][3]["arg"], [{"name": "axis", "i": 1}])
        both(self, ["ns+caffe2:"], [text], whole=True)
        r, root = opened(os.path.join(FIXTURES, "caffe.prototxt"), "ns+caffe:")
        net = named(*told(r, r.store.children(root)[0]))
        self.assertEqual(net["input_shape"], [{"dim": [1, 3, 8, 8]}])
        self.assertEqual(net["layer"][2]["pooling_param"], {"pool": 0, "kernel_size": 2, "stride": 2})
        both(self, ["ns+caffe:"], [os.path.join(FIXTURES, "caffe.prototxt")], whole=True)

    def test_types_of_the_schema(self):
        r, x, e = self.of(b'layer { name: "a" phase: TEST loss_weight: [1, 2.5, inf] propagate_down: [true, 0] loss_weight: -3 } layer [{ type: "b" }, { phase: 0 }]', "ns+caffe:")
        self.assertEqual(e, [])
        got = named(x, "object")["layer"]
        self.assertEqual(got, [{"name": "a", "phase": 1, "loss_weight": [1.0, 2.5, float("inf"), -3.0], "propagate_down": [True, False]}, {"type": "b"}, {"phase": 0}])
        # What does not fit the schema is there as it is, with an error.
        r, x, e = self.of(b'name: 5 layer { phase: OTHER loss_weight: 1 loss_weight: "x" loss_weight: 2 mine: 1 } input_dim: 3000000000 debug_info { a: 1 } layer: 7', "ns+caffe:")
        self.assertEqual(sorted({m for _, m in e}), ["the value does not have the type of the field"])
        self.assertEqual(len(e), 6)
        self.assertEqual(x[0], ("name", 5, "int"))
        self.assertEqual([(k, v) for k, v, _ in x[1][1][0][0]], [("phase", "OTHER"), ("loss_weight", [1.0, 2.0]), ("loss_weight", "x"), ("mine", 1)])
        both(self, ["ns+caffe:"], [self.file(b'name: 5 layer { phase: OTHER loss_weight: 1 loss_weight: "x" loss_weight: 2 mine: 1 } layer: 7')], whole=True)

    def test_damaged(self):
        for data, code in {
            b"x 42": "malformed", b"x: 09": "malformed", b"x: 10foo": "malformed", b"x: +1": "malformed", b"x: '\\q'": "malformed", b"x: '\\400'": "malformed", b"x: '\\uD800'": "malformed",
            b"x: '\\x'": "malformed", b"x: 'a\nb'": "malformed", b"x: < a: 1 }": "malformed", b"x: [1, {}]": "malformed", b"x: [{}, 1]": "malformed", b"x: [1 2]": "malformed",
            b"x: [1,]": "malformed", b"x: [[1]]": "malformed", b"x [1]": "malformed", b"[pkg.4ext]: 1": "malformed", b"[type.googleapis.com/pkg.M]: 1": "malformed", b"1: 2": "malformed",
            b"}": "malformed", b"x: -{}": "malformed",
            b"x:": "truncated", b"x": "truncated", b"x {": "truncated", b"x: < f:": "truncated", b"x: 'unterminated": "truncated", b"x: 1e+": "truncated", b"x: 0x": "truncated", b"x: [1,": "truncated",
            b"x: [1": "truncated", b"x { a: 1": "truncated", b"x: '\\u26": "truncated", b"[a.b": "truncated", b"x: [ 'a'": "truncated",
        }.items():
            with self.subTest(data):
                _, x, e = self.of(b"first: 1 " + data)
                self.assertEqual([c for c, _ in e], [code])
                self.assertEqual(x[0], ("first", 1, "int"))
        # Control characters are no text: after the beginning, where the forms are told apart, they are an error.
        _, x, e = self.of(b"first: 1 #" + b"c" * 100000 + b"\nx: 1\0")
        self.assertEqual((x[0], [c for c, _ in e]), (("first", 1, "int"), ["malformed"]))
        # The binary form is what is not text.
        self.assertEqual(self.of(b"\x08\x01")[1], [(1, 1, "int")])

    def test_depth_and_long_strings(self):
        deep = lambda n: b"a{" * n + b"b: 1" + b"}" * n  # noqa: E731
        self.assertEqual(self.of(deep(99))[2], [])
        self.assertEqual([c for c, _ in self.of(deep(100))[2]], ["limit"])
        for n in (5000, 70000, 300000, 1 << 20):
            r, x, e = self.of(b"# " + b"c" * 200000 + b"\ns: '" + b"\\n\\101z" * (n // 3) + b"'\nt: 2\n")
            self.assertEqual((e, len(x[0][1]), x[0][1][:3], x[1][1]), ([], n // 3 * 3, "\nAz", 2))
        r, root = opened(self.file(b"s: '" + b"z" * ((1 << 20) + 1) + b"' t: 2"), "ns+protobuf:")
        top = r.store.children(root)[0]
        s = r.store.node(r.store.children(r.store.children(top)[0])[0])
        self.assertEqual((s.kind, s.value, s.span), ("string", None, Span(s.span.source, 3, (1 << 20) + 3)))
        self.assertEqual(tree(r, top)[1][1], 2)
        self.assertEqual([c for c, _ in self.of(b"first: 1 " + b"x" * 200000 + b": 1")[2]], ["limit"])
        many = self.of(b"d: 1\n" * 70000, "ns+protobuf:")[1]
        self.assertEqual(len(many), 70000)
        self.assertNotIsInstance(self.of(b"s: 'a\xff'")[1][0][1], EncodedText)


if __name__ == "__main__":
    unittest.main()
