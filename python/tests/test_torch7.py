"""Lua Torch: the objects of a file, against the current pparse."""

import os
import random
import struct
import unittest

from tests.old import number, records, values
from tests.test_formats import both, errors, opened, read
from tests.test_ncnn import Files
from tests.test_truncation import FIXTURES

PATHS = [os.path.join(FIXTURES, "torch7", n) for n in ("tiny.t7", "tiny_ascii.t7", "gmodule.t7")]


def ints(*n, order="<"):
    return struct.pack("%s%di" % (order, len(n)), *n)


def text(s, order="<"):
    return ints(len(s), order=order) + s.encode()


class Torch7(Files):
    def one(self, data, name="a.t7"):
        r, n = opened(self.file(data, name), "ns+torch7:")
        return number(r.store.node(n).value), records(r, n), [c for c, _ in errors(r, n)]

    def test_against_the_current_pparse(self):
        for path, old in zip(PATHS, values(self, "torch7:Torch7", *PATHS)):
            with self.subTest(path):
                r, n = opened(path, "ns+torch7:")
                head, found = number(r.store.node(n).value), records(r, n)
                self.assertEqual((head["value"], head["encoding"], errors(r, n)), (old["value"], {"ascii": "text"}.get(old["encoding"], old["encoding"]), []))
                self.assertEqual([v["id"] for _, v, _, _ in found], [int(k) for k in old["objects"]])
                for (kind, v, span, items), was in zip(found, old["objects"].values()):
                    self.assertEqual((kind, v.get("class"), v.get("version")), (was["kind"], was.get("class"), was.get("version")))
                    for new, key in (("dtype", "type"), ("shape",) * 2, ("strides",) * 2, ("storage_offset",) * 2, ("storage",) * 2, ("size",) * 2, ("nbytes",) * 2, ("fields",) * 2, ("upvalues",) * 2, ("count",) * 2):
                        self.assertEqual(v.get(new), was.get(key), (v, key))
                    self.assertEqual(span[0], was.get("data_offset", was["offset"]))
                    # A text that is not UTF-8 is hexadecimal there, and a list in a list is not in it as one.
                    if kind == "list":
                        self.assertEqual([i[1]["value"] for i in items], was["items"])
                    elif kind == "table":
                        self.assertEqual(len(items), was["count"])

    def test_names(self):
        r, n = opened(PATHS[0], "ns+torch7:")
        self.assertEqual(read(r, PATHS[0], "ns+torch7:/modules.1.weight.storage"), struct.pack("<20f", *[i / 2 for i in range(20)]))
        names = [v.get("name") for _, v, _, _ in records(r, n)]
        self.assertIn("extra.call.upvalues.1", names)
        named = [x for x in names if x]
        self.assertEqual(len(named), len(set(named)))

    def test_other_orders_and_sizes(self):
        """Big endian, and a program whose long has 4 bytes: only what comes after a tensor's says that."""
        for order in "<>":
            for code, name in (("q", "I64"), ("i", "I32")):
                long = lambda *n: struct.pack("%s%d%s" % (order, len(n), code), *n)  # noqa: E731, B023
                data = ints(4, 1, order=order) + text("V 1", order) + text("torch.LongTensor", order) + ints(1, order=order) + long(2, 1, 1)
                data += ints(4, 2, order=order) + text("V 1", order) + text("torch.LongStorage", order) + long(2, 7, 8)
                head, found, bad = self.one(data)
                self.assertEqual((bad, found[0][1]["shape"], found[1][1]["dtype"], found[1][1]["size"]), ([], [2], name, 2))

    def test_deep_and_long(self):
        head, found, bad = self.one(b"".join(ints(3, i, 1, 2, 1) + b"x" for i in range(1, 2001)) + ints(1) + struct.pack("<d", 0.5))
        self.assertEqual((bad, len(found), found[-1][3][0][1], "name" in found[-1][1]), ([], 2000, {"key": "x", "value": 0.5}, False))
        long = "a" * (1 << 20) + "b"
        head, found, bad = self.one(ints(3, 1, 1, 2, 1) + b"k" + ints(2, len(long)) + long.encode())
        self.assertEqual((bad, found[0][3][0][1]["value"]), ([], {"length": len(long)}))
        numbers = b" ".join(b"%d" % (i % 7) for i in range(700000)) + b"\n"
        head, found, bad = self.one(b"4\n1\n3\nV 1\n16\ntorch.IntStorage\n700000\n" + numbers)
        self.assertEqual((bad, found[0][1]["nbytes"], found[0][1]["text"]), ([], len(numbers) - 1, True))

    def test_damaged(self):
        for data, code in ((ints(77, 1, 1), "malformed"), (ints(3, 1, -1), "malformed"), (ints(4, 1) + text("V x"), "malformed"), (ints(4, 1) + text("a b"), "malformed"), (ints(2, -1), "malformed"), (ints(3, 0, 1), "malformed"),
                           (ints(4, 1) + text("torch.FloatStorage") + struct.pack("<q", 1 << 50), "truncated"), (ints(4, 1) + text("torch.FloatTensor") + ints(999), "malformed"), (b"3\n1\nx\n", "malformed"), (b"1\n" + b"1" * 100, "malformed"),
                           (b"4\n1\n18\ntorch.FloatStorage\n3\n1 2 3", "truncated"), (ints(4, 1) + text("torch.FloatTensor") + ints(1) + struct.pack("<3q", -1, 1, 1) + ints(0, 0, 0, 0), "malformed")):
            with self.subTest(data):
                self.assertEqual(self.one(data)[2], [code])
        for path in PATHS:
            with open(path, "rb") as f:
                data = f.read()
            rng = random.Random(1)
            for i in range(60):
                b = bytearray(data)
                b[rng.randrange(len(b))] = rng.randrange(256)
                self.one(b)  # it ends

    def test_the_numbers_of_a_text_file(self):
        """A storage of a text file has its numbers as an array below it (yannt-j0u5.28.114): the same as those of the binary file."""
        binary, top = opened(PATHS[0], "ns+torch7:")
        r, n = opened(PATHS[1], "ns+torch7:")
        stored = {v["id"]: (v, span) for _, v, span, _ in records(binary, top) if "nbytes" in v}
        with open(PATHS[0], "rb") as f:
            data = f.read()
        seen = 0
        for kind, v, span, below in records(r, n):
            if not v.get("text"):
                self.assertNotIn("array", [k for k, *_ in below])
                continue
            (array, _, at, words), = below
            self.assertEqual((array, at), ("array", span))
            was, there = stored[v["id"]]
            code = {"F32": "f", "F64": "d", "I64": "q", "I32": "i", "F16": "e"}[v["dtype"]]
            self.assertEqual([w[1] for w in words], list(struct.unpack("<%d%s" % (was["size"], code), data[there[0] : there[0] + there[1]])), v["name"])
            self.assertTrue(all(w[0] in ("int", "float") and w[2][1] > 0 for w in words))
            seen += 1
        self.assertEqual(seen, 8)
        # More words than one record reads, some long; and a word that is no number.
        numbers = ["%.17g" % (i / 7) if i % 3 else str(-i) for i in range(3000)]
        head = b"4\n1\n3\nV 1\n19\ntorch.DoubleStorage\n3000\n"
        value, found, codes = self.one(head + " ".join(numbers).encode() + b"\n")
        words = found[0][3][0][3]
        self.assertEqual(([w[1] for w in words], codes), ([float(x) if "." in x or "e" in x else int(x) for x in numbers], []))
        r, n = opened(self.file(head + " ".join(numbers[:2000] + ["1x"] + numbers[2001:]).encode() + b"\n", "b.t7"), "ns+torch7:")
        array = next(iter(r.store.children(next(iter(r.store.children(n))))))
        # What came before the word stays.
        self.assertEqual((len(list(r.store.children(array))), errors(r, array)), (2000, [("malformed", "a word is not a number")]))

    def test_both_hosts(self):
        both(self, [], PATHS, whole=True)


if __name__ == "__main__":
    unittest.main()
