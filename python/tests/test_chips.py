"""Models that compilers write for chips: RKNN, kmodel, ESP-DL, HEF, QNN, Samsung's NNC and Ascend's om. Against the current pparse, and damaged files."""

import os
import struct
import unittest

from tests.old import asked, number, records
from tests.test_exports import all_errors, damage, there
from tests.test_formats import both, errors, opened
from tests.test_ncnn import Files


class Chips(Files):
    def whole(self, path, ns):
        """The value of the root and its children: (kind, value, span, children)."""
        r, n = opened(path, "ns+%s:" % ns)
        self.assertEqual(all_errors(r, n), [], path)
        return number(r.store.node(n).value), records(r, n)

    def message(self, data, ns, code="malformed"):
        """What is wrong with a file."""
        r, n = opened(self.file(data, "a.x"), "ns+%s:" % ns)
        found = all_errors(r, n)
        self.assertTrue(found, "nothing is wrong")
        self.assertEqual({c for c, _ in found}, {code}, found)
        return found[0][1]


def data(path):
    with open(path, "rb") as f:
        return f.read()


def put(b, at, n, form="<I"):
    b = bytearray(b)
    struct.pack_into(form, b, at, n)
    return bytes(b)


class Rknn(Chips):
    PATHS = there("rknn", "tiny.rknn", "shared.rknn", "legacy.rknn", "custom.rknn", "commands.rknn", "rv1106.rknn")
    OLD = """
def ask(p):
    from thirdparty.pparse.view.rknn import Rknn
    v = Rknn(tolerant=False).open_fpath(p)
    return {"version": v.metadata()["version"], "tasks": [[t["words"], t["offset"], t["length"]] for t in v.tasks()]}
"""

    def test_against_the_current_pparse(self):
        for path, old in zip(self.PATHS, asked(self, self.OLD, *self.PATHS)):
            root, parts = self.whole(path, "rknn")
            self.assertEqual(root, {"version": old["version"]}, path)
            if path.endswith("rv1106.rknn"):  # in the others they are in a section of the flatbuffer
                self.assertEqual([[v["words"], *s] for k, v, s, _ in parts if k == "task"], old["tasks"])

    def test_the_parts(self):
        found = [[(k, *s) for k, _, s, _ in self.whole(p, "rknn")[1]] for p in self.PATHS]
        self.assertEqual(found[2], [("payload", 24, 2), ("graph", 34, 115)])
        self.assertEqual(found[3], [("graph", 32, 12), ("custom", 52, 151), ("library", 211, 15)])
        self.assertEqual(found[5], [("metadata", 128, 360), ("weights", 584, 2), ("task", 576, 8), ("graph", 594, 12)])
        for path, parts in zip(self.PATHS, found):
            if len(parts) == 2 and "legacy" not in path:
                self.assertEqual([p[:2] for p in parts][0], ("payload", 64), path)
                self.assertEqual(sum(parts[1][1:]), os.path.getsize(path), path)

    def test_damaged(self):
        raw = data(self.PATHS[5])
        self.assertEqual(self.message(put(raw, 512 + 8, 8), "rknn"), "the commands of a task are not where the others are")
        self.assertEqual(self.message(put(raw, 512 + 12, 1), "rknn"), "the commands of a task are not where the others are")
        self.assertEqual(self.message(put(raw, 8, 5), "rknn", "unsupported"), "this version is not known")
        self.assertEqual(self.message(b"CYPTRKNN" + bytes(100), "rknn", "unsupported"), "the model is encrypted")
        self.assertEqual(self.message(put(raw, 16, 2**63, "<Q"), "rknn", "truncated"), "the file ends before what its header says")
        self.assertEqual(self.message(put(raw, 586, 0, "<Q"), "rknn"), "there is no JSON where it should be")
        for p in self.PATHS:
            damage(self, p, "ns+rknn:", 5)

    def test_both_hosts(self):
        both(self, ["ns+rknn:"], self.PATHS, whole=True)


class Kmodel(Chips):
    PATHS = there("kmodel", *("v%d.kmodel" % v for v in range(3, 8)))
    OLD = """
def ask(p):
    from thirdparty.pparse.view.kmodel import KModel
    v = KModel(tolerant=False).open_fpath(p)
    return [v.metadata(), [[r["name"], r["offset"], r["length"]] for r in v.regions()]]
"""

    def test_against_the_current_pparse(self):
        for path, (old, regions) in zip(self.PATHS, asked(self, self.OLD, *self.PATHS)):
            root, parts = self.whole(path, "kmodel")
            same = [k for k in root if k in old and k != "target"]
            self.assertEqual({k: root[k] for k in same}, {k: old[k] for k in same}, path)
            self.assertGreaterEqual(len(same), 3)
            layers = [p for p in parts if p[0] == "layer"]
            self.assertEqual(len(layers), old.get("layers", 0) if root["version"] < 5 else 0)
            found = [["constants", *s] for k, _, s, _ in parts if k == "constants"]
            for i, (_, v, _, below) in enumerate(p for p in parts if p[0] == "module"):
                theirs = old["modules"][i]
                self.assertEqual((v["kind"], v["version"], v["size"], sum(k[0] == "function" for k in below)), tuple(theirs[k] for k in ("kind", "version", "length", "functions")))
                found += [["module%d%s" % (i, x["name"]), *s] for k, x, s, _ in below if k == "section"]
            self.assertEqual(found, regions, path)

    def test_the_layers(self):
        self.assertEqual([(v["type"], s) for _, v, s, _ in self.whole(self.PATHS[0], "kmodel")[1]], [(18, (52, 60)), (15, (112, 16))])
        self.assertEqual([(v["type"], s) for k, v, s, _ in self.whole(self.PATHS[1], "kmodel")[1] if k == "layer"], [(4, (120, 76)), (9, (196, 32))])
        ((_, f, _, _), *_) = self.whole(self.PATHS[2], "kmodel")[1][0][3]
        self.assertEqual([(x["dtype"], x["start"], x["size"], x["shape"]) for x in f["inputs"] + f["outputs"]], [(9, 0, 16, [1, 4]), (9, 0, 16, [1, 4])])

    def test_damaged(self):
        v5, v6 = data(self.PATHS[2]), data(self.PATHS[3])
        self.assertEqual(self.message(put(v6, 4, 9), "kmodel", "unsupported"), "this version is not known")
        self.assertEqual(self.message(put(v5, 32 + 16 + 12, 1000), "kmodel"), "the header of a module is damaged")
        self.assertEqual(self.message(put(v6, 64 + 12, 1000), "kmodel"), "a function is not inside its module")
        for p in self.PATHS:
            damage(self, p, "ns+kmodel:", 1)

    def test_both_hosts(self):
        both(self, ["ns+kmodel:"], self.PATHS, whole=True)


class Espdl(Chips):
    PATHS = there("espdl", "gemm_c.espdl", "gemm_p4.espdl", "pdl2.espdl", "pdl3.espdl")
    OLD = """
def ask(p):
    from thirdparty.pparse.view.espdl import Espdl
    return Espdl(tolerant=False).open_fpath(p).metadata()
"""

    def test_against_the_current_pparse(self):
        for path, old in zip(self.PATHS, asked(self, self.OLD, *self.PATHS)):
            root, models = self.whole(path, "espdl")
            self.assertEqual(root, {k: old[k] for k in root}, path)
            self.assertEqual([(v["name"], v["format"], v["encrypted"], s) for _, v, s, _ in models],
                             [(m["name"] or "model", m["format"], m["encrypted"], (m["offset"] + 16, m["data_length"])) for m in old["models"]])

    def test_damaged(self):
        one, package = data(self.PATHS[0]), data(self.PATHS[2])
        self.assertEqual(self.message(put(one, 4, 1), "espdl", "unsupported"), "the model is encrypted")
        self.assertEqual(self.message(put(one, 4, 2), "espdl"), "the kind of encryption is not one that a model can have")
        self.assertEqual(self.message(put(one, 8, 5000), "espdl", "truncated"), "the file ends before what its header says")
        self.assertEqual(self.message(put(package, 4, 0), "espdl"), "a package has between 1 and 4096 models")
        self.assertEqual(self.message(put(package, 8, 4), "espdl"), "an entry of the package is damaged")
        for p in self.PATHS:
            damage(self, p, "ns+espdl:", 41)

    def test_both_hosts(self):
        both(self, ["ns+espdl:"], self.PATHS, whole=True)


class Hef(Chips):
    PATHS = there("hailo", *("v%d.hef" % v for v in range(4)))
    OLD = """
def ask(p):
    from thirdparty.pparse.view.hailo import Hailo
    v = Hailo(tolerant=False).open_fpath(p)
    return [v.metadata()["header"], [[r["name"], r["offset"], r["length"]] for r in v.regions()]]
"""

    def test_against_the_current_pparse(self):
        for path, (old, regions) in zip(self.PATHS, asked(self, self.OLD, *self.PATHS)):
            root, parts = self.whole(path, "hef")
            root = {("ccws_size_with_padding" if k == "ccws_size" and root["version"] == 3 else k): v for k, v in root.items()}
            self.assertEqual(root, {k: old[k] for k in root}, path)
            names = {"ccws": "CCWS", "resources": "external resources"}
            self.assertEqual([[names[k], *s] for k, _, s, _ in parts if k != "proto"], [r for r in regions if r[0] in names.values()])
            self.assertEqual(parts[0][2], (old["header_size"], old["proto_size"]))

    def test_damaged(self):
        last = data(self.PATHS[3])
        self.assertEqual(self.message(put(last, 28, 0xFFFFFFFF, ">I"), "hef"), "the sizes in the header do not fit together")
        self.assertEqual(self.message(put(last, 4, 4, ">I"), "hef", "unsupported"), "the header of this version is not known")
        for p in self.PATHS[:3]:
            damage(self, p, "ns+hef:", 1)

    def test_both_hosts(self):
        both(self, ["ns+hef:"], self.PATHS, whole=True)


class Qnn(Chips):
    PATHS = there("qnn", "context.bin", "wrapped.bin")

    def test_the_header(self):
        signature = "00000002000000020000000000000000"
        self.assertEqual(self.whole(self.PATHS[0], "qnn"), ({"signature": signature}, []))
        self.assertEqual(self.whole(self.PATHS[1], "qnn"), ({"signature": signature, "wrapper": {"signature": 7, "size": 80}}, [("context", {"name": "context"}, (272, 64), [])]))

    def test_damaged(self):
        raw = data(self.PATHS[1])
        self.assertEqual(self.message(put(raw, 256, 3), "qnn"), "it does not begin as a context of QNN")
        self.assertEqual(self.message(put(raw, 12, 15, "<Q"), "qnn"), "the size that the wrapper has is too small")
        self.assertEqual(self.message(put(raw, 12, 81, "<Q"), "qnn", "truncated"), "the file ends inside the header, or before what the wrapper says")
        damage(self, self.PATHS[1], "ns+qnn:", 1)

    def test_both_hosts(self):
        both(self, ["ns+qnn:"], self.PATHS, whole=True)


class SamsungNnc(Chips):
    PATHS = there("nnc", "v28.nnc", "v29.nnc", "v27.nnc")
    OLD = """
def ask(p):
    from thirdparty.pparse.view.nnc import NNC
    v = NNC(tolerant=False).open_fpath(p)
    return [v.metadata(), {r["name"]: [r["offset"], r["length"]] for r in v.regions()}]
"""

    def test_against_the_current_pparse(self):
        for path, (old, regions) in zip(self.PATHS[:2], asked(self, self.OLD, *self.PATHS[:2])):
            root, (model, program, *more) = self.whole(path, "samsung_nnc")
            self.assertEqual(root, {"form": "nnc3", "version": old["wrapper_version"]})
            self.assertEqual(list(model[2]), regions["ennc_flatbuffer"])
            ((_, head, _, parts),) = program[3]
            self.assertEqual((head["version"], head["model_name"], head["build"]), (old["ncp_version"], old["ncp_model_name"], old["ncp_build"]))
            found = {"ncp_" + v["name"] if k == "vector" else v["name"]: list(s) for k, v, s, _ in parts if s}
            found.update(zip(("weight[0]", "cdata[0]"), (list(s) for _, _, s, _ in more)))
            self.assertEqual(found, {k: regions[k] for k in found}, path)
            self.assertEqual(len(found), 6)

    def test_the_program_alone(self):
        for v in (27, 28):
            root, parts = self.whole(*there("nnc", "v%d.ncp" % v), "samsung_nnc")
            self.assertEqual((root["form"], root["version"], [x["name"] for _, x, _, _ in parts]), ("ncp", v, ["address", "memory", "group", "isa[0]", "weight[0]", "cdata[0]"]))

    def test_damaged(self):
        raw, program = data(self.PATHS[0]), data(*there("nnc", "v28.ncp"))
        self.assertEqual(self.message(put(raw, 24, 0), "samsung_nnc"), "the header of the file is damaged")
        self.assertEqual(self.message(put(raw, 40, 2**64 - 1, "<Q"), "samsung_nnc", "truncated"), "the file ends before what its header says")
        self.assertEqual(self.message(put(program, 4, 30), "samsung_nnc", "unsupported"), "the layout of this version is not known")
        self.assertEqual(self.message(put(program, 0x22C - 4, 0), "samsung_nnc"), "the header does not end as it should")
        self.assertEqual(self.message(put(program, 0x188, 2**31), "samsung_nnc"), "a table is not inside the program")
        self.assertEqual(self.message(put(program, 648 + 21 * 4, 99), "samsung_nnc"), "a part of the memory has an address that is not in the table")
        damage(self, *there("nnc", "v28.ncp"), "ns+samsung_nnc:", 3)
        damage(self, self.PATHS[0], "ns+samsung_nnc:", 41)

    def test_both_hosts(self):
        both(self, ["ns+samsung_nnc:"], self.PATHS[:2] + there("nnc", "v27.ncp", "v28.ncp"), whole=True)


class Om(Chips):
    PATHS = there("om", "model.om", "narrow.om", "encrypted.om", "camera.om")
    OLD = """
def ask(p):
    from thirdparty.pparse.view.om import Om
    v = Om(tolerant=False).open_fpath(p)
    return [v.metadata(), {r["name"].split(" ")[0]: [r["offset"], r["length"]] for r in v.regions()}]
"""

    def test_against_the_current_pparse(self):
        for path, (old, regions) in zip(self.PATHS[:3], asked(self, self.OLD, *self.PATHS[:3])):
            r, n = opened(path, "ns+om:")
            root, parts = number(r.store.node(n).value), records(r, n)
            head = {k: root["model_name" if k == "name" else k] for k in old["header"] if k == "name" or k in root}
            self.assertEqual({k: v or "" if k in ("checksum", "userdefineinfo") else v for k, v in head.items()}, {k: old["header"][k] for k in head}, path)
            self.assertGreater(len(head), 13)
            places = {v["name"]: list(s) for _, v, s, _ in parts}
            both_have = [k for k in places if k in regions]
            self.assertEqual({k: places[k] for k in both_have}, {k: regions[k] for k in both_have})
            self.assertIn("MODEL_DEF", both_have)
            if root["is_encrypt"]:
                self.assertEqual(all_errors(r, n), [("unsupported", "the model is encrypted")])
                continue
            self.assertEqual(errors(r, n), [])
            below = {v["name"]: c for _, v, _, c in parts}
            self.assertEqual([v["name"] for _, v, _, _ in below["TBE_KERNELS"]], old["kernels"])
            self.assertEqual([v for _, v, _, _ in below["DEVICE_CONFIG"]], old["devices"])
            ((_, group, _, tensors),) = below["MODEL_INOUT_INFO"]
            self.assertEqual([(v["name"], v["size"], v["shape"], v["shape_v2"]) for _, v, _, _ in tensors], [(t["name"], t["size"], t["shape"], t["shape_v2"]) for t in old["io"][group["name"]]])

    def test_a_model_for_cameras(self):
        root, parts = self.whole(self.PATHS[3], "om")
        self.assertEqual((root["form"], root["param_size"], [k for k, *_ in parts]), ("PICO", 64, ["parameters", "tfm", "model"]))
        items = parts[2][3]
        self.assertEqual([v["tag"] for _, v, _, _ in items], [0x800D, 0x600A, 0xC040, 0xC111, 0xC111])
        self.assertEqual([[v["value"] for _, v, _, _ in i[3]][0] for i in items[3:]], [b"conv".hex(), b"relu".hex()])
        self.assertEqual([[v["tag"] for _, v, _, _ in i[3]] for i in items[2][3]], [[], [0x6051, 0x8058], [0x6061, 0x8066]])

    def test_damaged(self):
        raw = data(self.PATHS[0])
        self.assertEqual(self.message(put(raw, 256, 0), "om"), "a file has between 1 and 32 partitions")
        self.assertEqual(self.message(put(raw, 256 + 8 + 16, 2**40, "<Q"), "om"), "the table of the partitions does not fit the file")
        self.assertEqual(self.message(put(raw, 1099, 0), "om"), "its records do not end where it does")
        self.assertEqual(self.message(put(raw, 1133, 500), "om"), "its records do not end where it does")
        self.assertEqual(self.message(put(raw, 408 + 8, 7), "om"), "the descriptions of the tensors are damaged")
        self.assertEqual(self.message(put(data(self.PATHS[3]), 16, 200), "om"), "the parts that the header names do not fit together")
        for p in self.PATHS:
            damage(self, p, "ns+om:", 7)

    def test_both_hosts(self):
        both(self, ["ns+om:"], self.PATHS, whole=True)


if __name__ == "__main__":
    unittest.main()
