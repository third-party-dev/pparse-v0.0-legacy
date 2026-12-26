"""Paddle: programs and parameters against what Paddle says of the samples (the lab of the current pparse), files of Paddle Lite against its
view (read only, in its own process), and damaged files."""

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

from tests.test_formats import both, errors, nodes, opened
from tests.test_tflite import OLD
from tests.test_truncation import FIXTURES

LAB = os.path.join(FIXTURES, "..", "..", "thirdparty_pparse", "tests", "labs", "paddle", "samples")
DTYPES = {"FP32": "F32", "FP16": "F16", "BF16": "BF16", "BOOL": "BOOL", "INT64": "I64", "INT8": "I8", "UINT8": "U8", "COMPLEX64": "C64"}

OLD_SCRIPT = """
import hashlib, json, sys
from thirdparty.pparse.view.paddle_lite import PaddleLite
v = PaddleLite().open_fpath(sys.argv[1])
h = v.header()
print(json.dumps([[h["meta_version"], h["opt_version"]], [[r["name"], r["type"], list(map(int, r["shape"])), r["offset"], hashlib.sha256(bytes(v.tensor(r["name"]).get_data_bytes())).hexdigest()] for r in v.records()],
    [[o["type"], o["inputs"], o["outputs"]] for o in v.program().ops(0)]]))
"""


def fixture(name):
    with open(os.path.join(FIXTURES, name), "rb") as f:
        return f.read()


def varint(n):
    out = b""
    while n > 0x7F:
        out, n = out + bytes([n & 0x7F | 0x80]), n >> 7
    return out + bytes([n])


def record(kind, shape, data=b"", levels=(), packed=False, version=0, size=None):
    dims = [varint(d & (1 << 64) - 1) for d in shape]
    desc = b"\x08" + varint(kind) + (b"\x12" + varint(sum(map(len, dims))) + b"".join(dims) if packed else b"".join(b"\x10" + d for d in dims))
    out = struct.pack("<IQ", version, len(levels)) + b"".join(struct.pack("<Q", 8 * len(v)) + struct.pack("<%dQ" % len(v), *v) for v in levels)
    return out + struct.pack("<II", 0, len(desc) if size is None else size) + desc + data


class Paddle(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = d.name

    def file(self, data, name="a.pdiparams"):
        path = os.path.join(self.dir, name)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def test_parameters_of_the_lab(self):
        if not os.path.isdir(LAB):
            self.skipTest("the current pparse is not here")
        files = ["legacy/tiny.pdiparams", "pir/tiny.pdiparams"] + ["bin/" + f for f in sorted(os.listdir(os.path.join(LAB, "bin"))) if f.endswith(".bin")]
        self.assertGreater(len(files), 9)
        for name in files:
            with self.subTest(name), open(os.path.join(LAB, name + ".oracle.json")) as f:
                want = json.load(f)["records"]
                r, root = opened(os.path.join(LAB, name), "ns+paddle-params:")
                got = []
                for n in r.store.children(root):
                    v, span = dict(r.store.node(n).value.pairs), r.store.node(n).span
                    got.append([v["name"], v["dtype"], v["shape"], v["nbytes"], span.offset, hashlib.sha256(b"".join(r.pieces(span))).hexdigest()])
                self.assertEqual(got, [[str(w["index"]), DTYPES[w["dtype"]], w["dims"], w["nbytes"], w["data_offset"], w["sha256"]] for w in want])

    def test_program_of_the_lab(self):
        if not os.path.isdir(LAB):
            self.skipTest("the current pparse is not here")
        with open(os.path.join(LAB, "legacy", "tiny.pdmodel.oracle.json")) as f:
            want = json.load(f)
        path = os.path.join(FIXTURES, "paddle.pdmodel")
        r, block = opened(path, "ns+paddle:/blocks/0")
        there = lambda part: len(r.store.children(r.node(path, "ns+paddle:/" + part)))  # noqa: E731
        value = lambda part: r.store.node(r.node(path, "ns+paddle:/" + part)).value  # noqa: E731
        (b,) = want["blocks"]
        self.assertEqual((there("blocks/0/vars"), there("blocks/0/ops"), there("op_version_map/pair")), (b["vars"], b["ops"], want["op_version_map_pairs"]))
        self.assertEqual((value("version/version"), value("blocks/0/parent_idx")), (want["version"], b["parent_idx"]))
        self.assertEqual(sorted({value("blocks/0/ops/%d/type" % i) for i in range(b["ops"])}), b["op_types"])
        self.assertEqual(errors(r, block), [])

    def look(self, data):
        r, n = opened(self.file(data), "ns+paddle-params:")
        return [(v["dtype"] if "dtype" in v else v["paddle_type"], v["shape"], v["nbytes"], v.get("lod_level"), len(e)) for v, e in nodes(r, n, "tensor")], errors(r, n)

    def test_parameters(self):
        data = record(5, [2], bytes(8)) + record(3, [2, 2], bytes(32), packed=True) + record(0, [3], bytes(3), levels=[[0, 1, 3], []]) + record(5, []) + bytes(4) + record(5, [0, 7])
        want = [("F32", [2], 8, None, 0), ("I64", [2, 2], 32, None, 0), ("BOOL", [3], 3, 2, 0), ("F32", [], 4, None, 0), ("F32", [0, 7], 0, None, 0)]
        self.assertEqual(self.look(data), (want, []))

    def test_damaged_parameters(self):
        ok = record(5, [2], bytes(8))
        for data, tensors, code in (
            (record(5, [1 << 40]), 0, "truncated"),
            (record(5, [1 << 62, 1 << 62]), 1, "malformed"),
            (record(5, [-1, 4], bytes(16)), 1, "malformed"),
            (record(7, [4], bytes(16)), 1, "unsupported"),
            (record(5, [2], bytes(8), size=0), 0, "malformed"),
            (record(5, [2], bytes(8), size=1 << 20), 0, "malformed"),
            (record(5, [2], bytes(8), size=3), 0, "malformed"),
            (record(5, [2], bytes(8), version=1), 0, "malformed"),
            (struct.pack("<IQ", 0, 1 << 60), 0, "malformed"),
            (struct.pack("<IQQ", 0, 1, (1 << 64) - 9) + bytes(40), 0, "truncated"),
            (b"\0" * 7, 0, "truncated"),
        ):
            have, why = self.look(ok + data)
            self.assertEqual((len(have) - 1, [w[0] for w in why]), (tensors, [code]), data[:40])
        self.assertEqual(self.look(b"\1" * 40)[1][0][0], "unsupported")

    def test_lite_against_the_old_view(self):
        if not os.path.isdir(OLD):
            self.skipTest("the current pparse is not here")
        for name in ("paddle-v1.nb", "paddle-v2.nb"):
            with self.subTest(name):
                path = os.path.join(FIXTURES, name)
                run = subprocess.run([sys.executable, "-P", "-c", OLD_SCRIPT, path], capture_output=True, env=dict(os.environ, PYTHONPATH=OLD), timeout=100, check=True, cwd=FIXTURES)
                header, tensors, ops = json.loads(run.stdout)
                r, root = opened(path, "ns+paddle-lite:")
                about = dict(r.store.node(root).value.pairs)
                self.assertEqual([about["meta_version"], about["opt_version"]], header)
                got = []
                for n in r.store.children(root):
                    if r.store.kind_of(n) == "tensor":
                        v, span = dict(r.store.node(n).value.pairs), r.store.node(n).span
                        got.append([v["name"], v["dtype"], v["shape"], span.offset, hashlib.sha256(b"".join(r.pieces(span))).hexdigest()])
                self.assertEqual(got, tensors)
                kinds = r.node(path, "ns+paddle-lite:/program#ns+paddle-lite-program:/blocks/0/ops")
                self.assertEqual(len(r.store.children(kinds)), len(ops))
                at = "ns+paddle-lite:/program#ns+paddle-lite-program:/blocks/0/ops/%d/type"
                self.assertEqual([r.store.node(r.node(path, at % i)).value for i in range(len(ops))], [o[0] for o in ops])

    def lite(self, name, *patches):
        data = bytearray(fixture(name))
        for at, form, value in patches:
            struct.pack_into(form, data, at, value)
        r, n = opened(self.file(bytes(data), "a.nb"), "ns+paddle-lite:")
        return len(nodes(r, n, "tensor")), [e for _, bad in nodes(r, n, "tensor") for e in bad], errors(r, n)

    def test_damaged_lite(self):
        end = 26 + struct.unpack_from("<Q", fixture("paddle-v2.nb"), 18)[0]
        first = end + 4 + struct.unpack_from("<H", fixture("paddle-v2.nb"), end + 2)[0] + 8
        self.assertEqual(self.lite("paddle-v2.nb"), (3, [], []))
        for patch, code in (
            ((18, "<Q", 1 << 50), "truncated"),
            ((18, "<Q", (1 << 64) - 1), "truncated"),
            ((18, "<Q", 2), "unsupported"),
            ((0, "<H", 3), "unsupported"),
            ((end, "<H", 1), "unsupported"),
            ((end + 2, "<H", 65535), "truncated"),
            ((first - 8, "<H", 2), "malformed"),
            ((first, "<I", 0xFFFFFF00), "truncated"),
            ((first + 4, "<I", 0), "malformed"),
            ((first + 4, "<I", 0x10000), "malformed"),
        ):
            have, _, why = self.lite("paddle-v2.nb", patch)
            self.assertEqual((have, [w[0] for w in why]), (0, [code]), patch)
        # Any other damage ends too, with an error or without.
        for name in ("paddle-v1.nb", "paddle-v2.nb"):
            for at in range(end, len(fixture(name)) - 3, 13):
                for value in (0, 0xFFFFFFFF, 0x7FFFFFF0):
                    self.lite(name, (at, "<I", value))

    def test_arrays_of_state_dicts(self):
        """The bytes of an array, which protocol 2 has as text."""
        ways = (("paddle-p4.pdparams", ""), ("paddle-p2.pdparams", "/1/0#dat+latin1:/"))
        for name, shape in (("fc1.weight", 48), ("fc1.bias", 12)):
            got = []
            for file, more in ways:
                path = os.path.join(FIXTURES, file)
                r, _ = opened(path, "ns+pickle:")
                got.append(b"".join(r.pieces(r.data(r.resolve(path + "#ns+pickle:/%s/1/4%s" % (name, more))))))
            self.assertEqual((len(got[0]), got[0]), (shape, got[1]))
        for file, more in ways:
            both(self, ["ns+pickle:/fc1.weight/1/4" + more.partition("#")[0]] + ([more.partition("#")[2]] if more else []), [os.path.join(FIXTURES, file)])
        both(self, ["dat+latin1:/"], [self.file(b"abc\xc3"), self.file("\u0100".encode(), "b"), self.file(b"", "c")])

    def test_both_hosts(self):
        both(self, ["ns+paddle-params:/1"], [os.path.join(FIXTURES, "paddle.pdiparams")], whole=True)
        both(self, ["ns+paddle:/blocks/0/ops/2/type"], [os.path.join(FIXTURES, "paddle.pdmodel")], whole=True)
        both(self, ["ns+paddle-lite:/fc.b"], [os.path.join(FIXTURES, f) for f in ("paddle-v1.nb", "paddle-v2.nb")], whole=True)


if __name__ == "__main__":
    unittest.main()
