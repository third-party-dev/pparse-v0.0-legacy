"""Qualcomm DLC: the members of an archive, against the current pparse."""

import os
import unittest
import zipfile

from tests.old import OLD, number, plain, records, values  # noqa: F401
from tests.test_formats import both, errors, opened, read
from tests.test_ncnn import Files
from tests.test_truncation import FIXTURES, any_cut, tree

HERE = os.path.join(FIXTURES, "dlc")
MODEL = os.path.join(HERE, "model")
#: Archive: its members, how they open, and what the current pparse calls the root.
MEMBERS = {
    "v3.dlc": (("model", "ns+dlc:/data"), ("model.params", "ns+dlc:/data")),
    "v4.dlc": (("model", "ns+dlc:/data"), ("model.params", "ns+dlc:/data")),
    "nr64.dlc": (("model", "ns+dlc:/data"), ("model.params", "ns+dlc:/data")),
}


def table(r, n):
    """The document below a node."""
    while r.store.kind_of(n) != "object":
        (n,) = r.store.children(n)
    return plain(r, n)


def clean(x):
    """Without what only one of the two shows: bytes, which the current pparse has not read or has as numbers."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items() if k not in ("bytes", "params", "byte_list")}
    return [clean(v) for v in x] if isinstance(x, list) else x


class Dlc(Files):
    def test_against_the_current_pparse(self):
        paths = [os.path.join(HERE, a) for a in MEMBERS]
        for path, old in zip(paths, values(self, "dlc:Dlc", *paths)):
            for member, part in MEMBERS[os.path.basename(path)]:
                with self.subTest(path=path, member=member):
                    r, n = opened(path, "ns+zip:/%s#%s" % (member, part))
                    self.assertEqual(errors(r, n), [])
                    new = clean(table(r, n))
                    self.assertTrue(new)
                    self.assertEqual(new, clean(old["parts"][member]["tables"]["root_table"]))

    def test_the_header(self):
        r, n = opened(MODEL, "ns+dlc:")
        self.assertEqual(number(r.store.node(n).value), {"version": "4.0", "identifier": "NETD"})
        with open(MODEL, "rb") as f:
            data = f.read()
        self.assertEqual(records(r, n)[0][2], (8, len(data) - 8))
        r, n = opened(self.file(data[:2] + b"\x02" + data[3:], "model"), "ns+dlc:")
        self.assertEqual([c for c, _ in errors(r, n)], ["unsupported"])
        for cut in (*range(0, 40), *range(40, len(data), 9)):
            r, n = opened(self.file(data[:cut], "model"), "ns+dlc:")
            self.assertTrue(any_cut(tree(r.store, n)), cut)

    def test_the_first_files_have_no_header(self):
        path = os.path.join(HERE, "v3.dlc")
        for member, part in (("model", "ns+dlc-v3-model:"), ("model.params", "ns+dlc-v3-params:")):
            r, n = opened(path, "ns+zip:/%s#ns+dlc:/data" % member)
            with zipfile.ZipFile(path) as z:
                bare = self.file(z.read(member)[8:], member)
            s, m = opened(bare, part)
            self.assertEqual(errors(s, m), [])
            self.assertEqual(clean(table(s, m)), clean(table(r, n)))

    def test_the_parameters_in_a_vector(self):
        path = os.path.join(HERE, "nr64.dlc")
        r, n = opened(path, "ns+zip:/model.params#ns+dlc:/data#ns+dlc-v4-params64:/params#ns+dlc-v4-params:")
        self.assertEqual(errors(r, n), [])
        self.assertIn("graphs", table(r, n))

    def test_the_lengths_have_64_bits(self):
        """What the converter writes: an offset and a length of 8 bytes each. Read with 4, the data began 4 bytes too early ."""
        buffers = []
        r, n = opened(os.path.join(HERE, "nr64.dlc"), "ns+zip:/model.params#ns+dlc:/data#ns+dlc-v4-params64:/buffers")
        for k in range(len(r.store.children(n))):
            buffers.append(read(r, os.path.join(HERE, "nr64.dlc"), "ns+zip:/model.params#ns+dlc:/data#ns+dlc-v4-params64:/buffers/%d/bytes" % k))
        self.assertEqual(buffers, [bytes(range(24)), bytes([1, 0, 0, 0, 2, 0, 0, 0])])

    def test_both_hosts(self):
        both(self, [], [MODEL], whole=True)
        both(self, ["ns+zip:/model.params#ns+dlc:/data"], [os.path.join(HERE, n) for n in ("v4.dlc", "nr64.dlc")])


if __name__ == "__main__":
    unittest.main()
