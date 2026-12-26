"""The models of JOYY's VNN SDK: against the current pparse, and damaged files."""

import os
import struct
import unittest

from tests.old import asked
from tests.test_chips import Chips, data, put
from tests.test_exports import damage, there
from tests.test_formats import both

PATHS = there("vnnmodel", "layers.vnnmodel", "one.vnnmodel")
#: The public models of https://gitee.com/flyaha/VNN, which are not in the repository: a folder of .vnnmodel files.
SAMPLES = os.environ.get("PPARSE_VNN_SAMPLES")
OLD = """
def ask(p):
    from thirdparty.pparse.view.vnnmodel import Vnn
    v = Vnn().open_fpath(p)._value()
    out = {k: v[k] for k in ("module", "versions", "network_names", "header_length", "kernel_offset", "end")}
    out["networks"] = [dict({k: x for k, x in n.items() if k not in ("layers", "layer_names", "codes")},
                            layers=[dict({k: x for k, x in l.items() if k != "tensors"}, tensors=[[part, t["shape"], t["offset"], t["nbytes"]] for part, t in l["tensors"].items()])
                                    for l in n["layers"]])
                       for n in v["networks"]]
    out["targets"] = v["targets"]
    return out
"""


def same_float(v):
    return struct.unpack("<f", struct.pack("<f", v))[0] if isinstance(v, float) else v


class VnnModel(Chips):
    def compare(self, path, old):
        root, parts = self.whole(path, "vnnmodel")
        self.assertEqual(root, {k: old[k] for k in ("module", "versions", "network_names")}, path)
        kinds = [p[0] for p in parts]
        self.assertEqual(parts[0][2], (0, old["header_length"]), path)
        networks = []
        for kind, v, span, kids in parts:
            if kind != "network":
                continue
            n = dict(v, offset=kids[0][2][0], header_length=kids[0][2][1])
            del n["index"], n["layer_count"]
            n["layers"] = [dict(x, offset=s[0], length=s[1], tensors=[[t["name"], t["shape"], *ts] for k, t, ts, _ in grand]) for k, x, s, grand in kids[1:]]
            networks.append(n)
        for n in old["networks"]:
            for layer in n["layers"]:
                layer["attributes"] = {k: same_float(x) for k, x in layer["attributes"].items()}
        self.assertEqual(networks, old["networks"], path)
        names = parts[kinds.index("names")]
        self.assertEqual(names[2][0], old["kernel_offset"], path)
        targets = [dict(v, kernels=[{k: x for k, x in kv.items()} for _, kv, _, _ in kids[1:]]) for kind, v, _, kids in parts if kind == "target"]
        self.assertEqual(targets, old["targets"], path)
        last = parts[-1][3][-1][2] if parts[-1][3] else None
        self.assertEqual(sum(last), old["end"], path)

    def test_against_the_current_pparse(self):
        for path, old in zip(PATHS, asked(self, OLD, *PATHS)):
            self.compare(path, old)

    @unittest.skipIf(SAMPLES is None, "PPARSE_VNN_SAMPLES: a folder of the public models")
    def test_public_models(self):
        paths = sorted(os.path.join(SAMPLES, n) for n in os.listdir(SAMPLES) if n.endswith(".vnnmodel"))
        for path, old in zip(paths, asked(self, OLD, *paths)):
            self.compare(path, old)

    def test_damaged(self):
        for path in PATHS:
            damage(self, path, "ns+vnnmodel:", 3)
        b = data(PATHS[1])
        self.assertEqual(self.message(b"/N\0\1" + b[4:], "vnnmodel"), "it does not begin as a VNN model")
        self.assertEqual(self.message(b.replace(b"VNModelInfoArr", b"VNModelInfoArx"), "vnnmodel"), "a part of the model is not where it should be")
        self.assertEqual(self.message(b.replace(b"\x04\x00\x00\x00\x00\x00\x00\x00conv", b"\x04\x00\x00\x00\x00\x00\x00\x00conw", 1), "vnnmodel"), "a layer is not the one that the network lists")
        self.assertEqual(self.message(b.replace(b"Conv2dInfo", b"Conv3dInfo"), "vnnmodel", "unsupported"), "a layer is of a type that is not known")
        self.assertEqual(self.message(put(b, b.rindex(b"only") + 3, ord("x"), "<B"), "vnnmodel"), "the kernels are of other networks than the model has")
        self.assertEqual(self.message(b[:-1], "vnnmodel", "truncated"), "the file ends before what the model says")

    def test_both_hosts(self):
        both(self, ["ns+vnnmodel:"], PATHS, whole=True)


if __name__ == "__main__":
    unittest.main()
