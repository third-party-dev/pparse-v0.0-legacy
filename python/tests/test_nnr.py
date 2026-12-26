"""NNR: the samples of NNCodec and nncodec2 with their own decoded values (the current pparse's, read only), and streams written here."""

import array
import glob
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest

from tests.test_formats import both, errors, nodes, opened, read
from tests.test_truncation import _REG, FIXTURES
from tests.test_two_host import rust_binary

sys.path.insert(0, os.path.join(FIXTURES, "generators"))
import nnr as gen  # noqa: E402

PARTS = os.path.join(FIXTURES, "parts.nnc")
SAMPLES = os.path.abspath(gen.SAMPLES)
WHOLE = sorted(glob.glob(os.path.join(SAMPLES, "*.nnc")) + glob.glob(os.path.join(SAMPLES, "edition2", "*.nnc")))
UPDATES = sorted(glob.glob(os.path.join(SAMPLES, "updates", "*.nnc")))
ROOT = "ns+nnr:/"


def values(path, name, dtype):
    r, _ = opened(path, ROOT)
    return array.array("i" if dtype == "I32" else "f", read(r, path, ROOT + name))


class Nnr(unittest.TestCase):
    def file(self, *units):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        path = os.path.join(d.name, "a.nnc")
        with open(path, "wb") as f:
            f.write(b"".join(units))
        return path

    def test_values(self):
        self.assertGreaterEqual(len(WHOLE), 14)
        for path in WHOLE:
            with self.subTest(os.path.relpath(path, SAMPLES)), open(path[:-4] + ".oracle.json") as f:
                oracle = json.load(f)
                r, root = opened(path, ROOT)
                self.assertEqual(errors(r, root), [])
                tensors = {v["name"]: v for v, e in nodes(r, root, "tensor") if not self.assertEqual(e, [])}
                self.assertLessEqual(set(oracle), set(tensors))
                for name, want in oracle.items():
                    t = tensors[name]
                    self.assertEqual(list(t["shape"]), want["shape"], name)
                    got = values(path, name, t["dtype"])
                    if os.path.basename(path) == "block.nnc" and SAMPLES == os.path.dirname(path) and name == "c.weight":
                        # NNCodec gives the product with the scales, of which there is one for each row.
                        scale = values(path, "c.weight_scaling", "F32")
                        got = array.array("f", (v * scale[i // (len(got) // len(scale))] for i, v in enumerate(got)))
                    if want["dtype"] == "float64":
                        got = array.array("d", got)
                    self.assertEqual(hashlib.sha256(got.tobytes()).hexdigest(), want["sha256"], name)

    def chain(self, case, n):
        return [os.path.join(SAMPLES, "updates", "%s_%d.nnc" % (case, i)) for i in range(n, 0, -1)]

    def test_updates(self):
        """An update with the ones before it, in both orders, has the values of nncodec2."""
        self.assertEqual(len(UPDATES), 9)
        for path in UPDATES:
            case, n = os.path.basename(path)[:-4].rsplit("_", 1)
            _, *earlier = self.chain(case, int(n))
            with self.subTest(case, n=n), open(path[:-4] + ".oracle.json") as f:
                oracle = json.load(f)
                for given in (earlier, earlier[::-1]):
                    r, root = opened(path, ROOT, earlier=given)
                    self.assertEqual(errors(r, root), [])
                    tensors = nodes(r, root, "tensor")
                    self.assertEqual({v["name"] for v, _ in tensors}, set(oracle))
                    for v, e in tensors:
                        self.assertEqual((e, v.get("update")), ([], True), v)
                        got = read(r, path, ROOT + v["name"])
                        self.assertEqual(hashlib.sha256(got).hexdigest(), oracle[v["name"]]["sha256"], v["name"])

    def test_the_dump_says_which_updates_were_read(self):
        path, *earlier = self.chain("tca", 3)
        r, _ = opened(path, ROOT, earlier=earlier)
        read(r, path, ROOT + "b.weight")
        store = r.store
        fixed = next(v for _, v in store.fixed_states() if "earlier" in dict(v.pairs))
        self.assertEqual([store.source(s.source).unipath for s in dict(fixed.pairs)["earlier"]], ["file://" + os.path.realpath(p) for p in earlier])
        used = {i.source for s in store.sources.values() if s.derivation for i in s.derivation.inputs}
        self.assertLessEqual({s.source for s in dict(fixed.pairs)["earlier"]}, used)

    def test_missing_updates(self):
        """Without all of what it needs an update says so. For the history only the packed data knows."""
        for case, n, given in (("tca", 2, []), ("tca", 3, [1]), ("tca_hdsp", 3, [1])):
            path = self.chain(case, n)[0]
            r, root = opened(path, ROOT, earlier=[self.chain(case, i)[0] for i in given])
            found = nodes(r, root, "tensor")
            self.assertTrue(found)
            for _, e in found:
                self.assertEqual([c for c, _ in e], ["unsupported"])
                self.assertIn("--earlier", e[0][1])
        path = self.chain("hdsp", 3)[0]
        for given in ([], [2]):
            r, root = opened(path, ROOT, earlier=[self.chain("hdsp", i)[0] for i in given])
            why = []
            for v, _ in nodes(r, root, "tensor"):
                span = r.data(r.resolve(path, ROOT + v["name"]))
                if len(b"".join(r.pieces(span))) < span.length:
                    why.append(r.why_short(span))
            self.assertTrue(why)
            for w in why:
                self.assertIn("--earlier", w)

    def test_wrong_updates(self):
        path, before, first = self.chain("tca", 3)
        with open(before, "rb") as f:
            whole = f.read()
        cut, none = self.file(whole[:-9]), self.file(b"no such file")
        for given, want in (([before, before, first], "same depth"), ([cut, first], "not whole"), ([none], "no NNR file")):
            with self.subTest(want):
                r, root = opened(path, ROOT, earlier=given)
                got = errors(r, root) + [x for _, e in nodes(r, root, "tensor") for x in e]
                self.assertTrue(got)
                for _, m in got:
                    self.assertIn(want, m)
        # Of another model: the values cannot be right, and nothing breaks.
        r, root = opened(path, ROOT, earlier=[os.path.join(SAMPLES, "small.nnc")])
        self.assertTrue(all(e for _, e in nodes(r, root, "tensor")))
        for n in range(0, len(whole), 97):
            damaged = bytearray(whole)
            damaged[n] ^= 0x11
            r, root = opened(path, ROOT, earlier=[self.file(damaged), first])
            for v, e in nodes(r, root, "tensor"):
                self.assertNotIn("internal", [c for c, _ in e])
                if not e:
                    read(r, path, ROOT + v["name"])

    def test_shapes(self):
        """A shape that the file leaves out is that of the model with this name."""
        base = self.file(gen.start(), gen.parameters(), gen.unit(gen.NDU, gen.header("a", [3]) + gen.floats(7, 8, 9)))
        path = self.file(gen.start(), gen.parameters(), gen.unit(gen.NDU, gen.header("a", None) + gen.floats(1, 2, 3)), gen.unit(gen.NDU, gen.header("b", None)))
        r, root = opened(path, ROOT, shapes=[base])
        (a, no), (b, e) = nodes(r, root, "tensor")
        self.assertEqual((list(a["shape"]), no, b["shape"]), ([3], [], None))
        self.assertIn("--shapes", e[0][1])
        self.assertEqual(read(r, path, ROOT + "a"), gen.floats(1, 2, 3))
        both(self, [ROOT], [path], whole=True, more=["--shapes", base])

    def test_no_unary_length(self):
        """A unit that does not say how long its unary codes are means 9 (yannt-h0u). The payload is made here, as test_codecs.test_large_levels."""
        payload = bytes.fromhex("8d00165cc93000cf4b7f80")
        for profile in (0, 1):
            place = [0] if profile else []
            for said in (None, 9):
                b = gen.Bits().u(5, gen.INT).u(1, 0).u(1, 0).u(1, 1).string("a")
                for bit in place:
                    b.u(1, bit)
                b.u(1, 0).u(1, 1).u(1, said is not None).u(4, 0).ue(1, 1).ue(7, 4)
                if said is not None:
                    b.u(8, said)
                path = self.file(gen.start(profile), gen.parameters(), gen.unit(gen.NDU, b.align().bytes() + payload))
                with self.subTest(profile=profile, said=said):
                    r, root = opened(path, ROOT)
                    self.assertEqual(errors(r, root), [])
                    self.assertEqual(list(values(path, "a", "I32")), [5, -3, 0, 100000])
        both(self, [ROOT + "a"], [path], whole=True)

    def test_what_nobody_takes(self):
        both(self, [], [os.path.join(FIXTURES, "model.safetensors")], whole=True, more=["--earlier", PARTS])
        both(self, [ROOT], [PARTS], more=["--earlier", PARTS + "x"])

    def test_no_shape(self):
        r, root = opened(self.file(gen.start(), gen.parameters(), gen.unit(gen.NDU, gen.header("a", None))), ROOT)
        (v, e), = nodes(r, root, "tensor")
        self.assertIsNone(v["shape"])
        self.assertEqual([c for c, _ in e], ["unsupported"])

    def test_parts(self):
        r, root = opened(PARTS, ROOT)
        self.assertEqual(errors(r, root), [])
        t = {v["name"]: (list(v["shape"] or []), v["payload"], e) for v, e in nodes(r, root, "tensor")}
        self.assertEqual(t["raw"], ([2, 3], "RAW_FLOAT", []))
        self.assertEqual(list(values(PARTS, "raw", "F32")), [0, 1, 2, 3, 4, 5])
        self.assertEqual(list(values(PARTS, "split", "F32")), [5, 6, 7, 8, 9])
        self.assertEqual(len(values(PARTS, "empty", "F32")), 0)
        self.assertEqual([c for c, _ in t["later"][2]], ["unsupported"])
        whole = os.path.join(SAMPLES, "block_bn.nnc")
        for name in ("c.weight", "c.bias", "bn.running_var"):
            self.assertEqual(values(PARTS, name, "F32"), values(whole, name, "F32"), name)
        units = [v for v, _ in nodes(r, root, "unit")]
        self.assertEqual([v["type"] for v in units], ["STR", "MPS", "TPL", "TPL", "QNT"])
        self.assertEqual((units[2]["format"], list(units[3]["names"])), ("ONNX", ["raw", "split", "c.weight"]))
        topology = next(n for n in r.store.children(root) if dict(r.store.node(n).value.pairs).get("format") == "ONNX")
        self.assertEqual(len(r.store.children(topology)), 1)

    def test_missing_parts(self):
        three = list(gen.units(gen.split(gen.header("a", [5]), gen.floats(*range(5)), 3)))
        raw = gen.unit(gen.NDU, gen.header("b", [1]) + gen.floats(1))
        for case, some in (("middle", [three[0], three[2]]), ("end", three[:2])):
            for after in ([], [raw]):
                with self.subTest(case, after=bool(after)):
                    path = self.file(gen.start(), gen.parameters(), *some, *after)
                    r, root = opened(path, ROOT)
                    t = nodes(r, root, "tensor")
                    self.assertIn("missing", t[0][1][0][1])
                    if after:
                        self.assertEqual((t[-1][0]["name"], t[-1][1]), ("b", []))

    def test_large_unit(self):
        path = self.file(gen.start(), gen.parameters(), gen.unit(gen.NDU, gen.header("big", [90000]) + bytes(360000)), gen.unit(gen.NDU, gen.header("b", [1]) + gen.floats(3)))
        self.assertEqual((len(values(path, "big", "F32")), list(values(path, "b", "F32"))), (90000, [3]))

    def test_damage(self):
        begin = gen.start() + gen.parameters()
        cases = [
            (gen.unit(gen.NDU, gen.header("a", [3]) + bytes(4)), "do not have the length"),
            (gen.unit(gen.NDU, gen.header("a", [1 << 30] * 4) + bytes(4)), "too large"),
            (gen.unit(gen.LPS, b"\0") + gen.unit(gen.NDU, gen.header("a", [3]) + bytes(12)), None),
            (gen.unit(gen.NDU, b"\xf8\0"), "type of the payload"),
            (gen.unit(gen.NDU, gen.header("abc", [3])[:3]), "longer than the unit"),
            (b"\0\1\0\0\0", "cannot be right"),
            (b"\x7f\xff\x14", "ends inside a unit"),
        ]
        for more, want in cases:
            with self.subTest(want):
                path = self.file(begin, more)
                r, root = opened(path, ROOT)
                got = [m for _, m in errors(r, root)] + [m for _, e in nodes(r, root, None) for _, m in e]
                self.assertEqual(len(got), 0 if want is None else 1, got)
                self.assertIn(want or "", "".join(got))

    def test_payload_that_is_none(self):
        """The header is right; that the values are not shows when they are read."""
        path = self.file(gen.start(), gen.parameters(), gen.unit(gen.NDU, gen.header("a", [3], gen.FLOAT) + bytes(4)))
        r, root = opened(path, ROOT)
        self.assertEqual(errors(r, root), [])
        self.assertEqual(read(r, path, ROOT + "a"), b"")
        rust = rust_binary()
        if rust is None:
            self.skipTest("the Rust host cannot be built here")
        both(self, [ROOT + "a"], [path])
        got = subprocess.run([rust, "get", path, ROOT + "a", "--bytes", "--plugins", _REG["d"]], capture_output=True)
        self.assertEqual((got.returncode, got.stdout), (2, b""))
        self.assertIn(b"coded in none of the known ways", got.stderr)

    def test_damaged_values(self):
        with open(os.path.join(SAMPLES, "small.nnc"), "rb") as f:
            data = bytearray(f.read())
        data[-3] ^= 0x5A
        path = self.file(data)
        r, _ = opened(path, ROOT)
        try:
            self.assertEqual(len(read(r, path, ROOT + "a.weight")) % 4, 0)
        except Exception as e:  # noqa: BLE001
            self.assertNotIn("internal", str(e).lower())

    def test_both_hosts(self):
        both(self, [ROOT], [PARTS, os.path.join(SAMPLES, "mixed_codebook.nnc"), UPDATES[1]], whole=True)
        for case in ("tca", "hdsp", "tca_hdsp"):
            path, *earlier = self.chain(case, 3)
            more = [x for p in earlier for x in ("--earlier", p)]
            both(self, [ROOT], [path], whole=True, more=more)
            both(self, [ROOT + "b.weight"], [path], more=more)
        both(self, [ROOT + "c.weight"], [PARTS, os.path.join(SAMPLES, "block.nnc"), os.path.join(SAMPLES, "edition2", "block.nnc")])
