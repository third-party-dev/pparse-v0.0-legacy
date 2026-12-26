"""TensorRT plans: the envelope, the tensor table of NGNE, bundles of GPU code and the tagged stream, against the current pparse; damaged files."""

import os
import struct
import tempfile
import unittest

from tests.old import asked, records
from tests.test_chips import Chips, data, put
from tests.test_exports import all_errors, damage, there
from tests.test_formats import both, opened

PATHS = there("tensorrt", "raw0.trt", "raw60.trt", "modern.engine", "sections.plan", "unknown.plan", "tagged.trt", "tagged-modern.engine", "payload.engine", "payload-ef.engine")
#: The current pparse does not open the kernels.
BLOB, = there("tensorrt", "blob.trt")
OLD = """
def ask(p):
    from thirdparty.pparse.view.tensorrt import TensorRTPayload
    v = TensorRTPayload(tolerant=False).open_fpath(p)
    root = v.root_node().value
    payloads = [s["payload"].value for s in root["sections"] if "payload" in s]
    graph = root.get("graph")
    return {
        "header": root["header"],
        "regions": [[r["name"], r["offset"], r["length"]] for r in root["regions"]],
        "tensors": [[t["name"], t["type"], t["dtype_id"], t["shape"], t["dimensions_raw"], t["storage_array_raw"], t["record_offset"], t["metadata_length"]] for p in payloads for t in p["tensors"]],
        "fatbins": [[f["offset"], f["length"]] for p in payloads for f in p["fatbinaries"]],
        "layers": graph and [[l["kind"], l["name"], l["tensor_tag"], [[t["name"], t["ints_0"], t["shape_raw"]] for t in l["inputs"]], [[t["name"], t["ints_0"], t["shape_raw"]] for t in l["outputs"]], l.get("origins")] for l in graph["layers"]],
        "blobs": graph and [[b["offset"], b["length"]] for b in graph["blobs"]],
        "complete": graph and graph["complete"],
    }
"""
#: The names of the regions of the current pparse here.
NAMES = {"Ultralytics wrapper": "wrapper", "ftrt header": "header", "directory entry": "entry", "alignment": "padding", "ptrt header": "header", "ptrt payload": "payload", "ptrt trailer": "trailer",
         "NGNE signature": "signature", "NGNE payload": "payload", "ftrt trailer": "trailer", "ftrt tail": "tail", "plan payload": "payload"}
SCALARS = {0x8002, 0x8003, 0x8006, 0x8007, 0x8008, 0x8009, 0x800A, 0x800B, 0x800C, 0x8019}
AFTER = ("tensor", "weights", "fatbin")


def regions(parts):
    """The parts of the envelope in the order of the file, as the current pparse lists them."""
    out = []
    for kind, value, span, kids in parts:
        if kind in AFTER or kind == "array":
            continue
        inner = [k for k in kids if k[0] != "node"]
        if kind == "section" and inner:
            out += [[k[0], *k[2]] for k in inner]
        else:
            out.append([value["name"] if kind == "section" else kind, *span])
    return out


def ints(node):
    kind, value, _, kids = node
    if kind != "array" or "tag" not in value or len(kids) != 2 or kids[0][0] != "i32" or kids[1][0] != "array":
        return None
    a = kids[1]
    if a[1].get("element") not in (0x8007, 0x8009) or a[1]["count"] != kids[0][1] or len(a[3]) != a[1]["count"]:
        return None
    return [k[1] for k in a[3]]


def tensor(node):
    kids = node[3]
    if not kids or kids[0][0] != "string":
        return None
    lists = [ints(k) for k in kids[1:3] if "tag" in (k[1] or {})]
    if len(lists) != 2 or None in lists:
        return None
    return [kids[0][1], *lists]


def objects(node):
    """Whether an array of the stream holds objects."""
    v = node[1]
    return node[0] == "array" and "element" in v and v["element"] not in SCALARS and not v.get("guessed")


def layers(stream):
    """The layers in the stream, in its order, as the current pparse finds them."""
    found, todo = [], [stream]
    while todo:
        node = todo.pop(0)
        kind, value, _, kids = node
        todo[:0] = [k for k in kids if k[0] == "array"]
        if "tag" not in (value or {}) or len(kids) < 5 or [k[0] for k in kids[:5]] != ["u64", "array", "u64", "array", "string"]:
            continue
        if not (objects(kids[1]) and objects(kids[3])) or kids[0][1] != kids[1][1]["count"] or kids[2][1] != kids[3][1]["count"] or kids[1][1]["element"] != kids[3][1]["element"]:
            continue
        inputs, outputs = [tensor(k) for k in kids[1][3]], [tensor(k) for k in kids[3][3]]
        if None in inputs or None in outputs:
            continue
        origin = None
        if len(kids) > 5 and kids[5][0] == "string":
            parts = kids[5][1].split("\x1e") if kids[5][1] else []
            origin = [p[13:-1] for p in parts] if all(p.startswith("[ONNX Layer: ") and p.endswith("]") for p in parts) else None
        found.append([value["tag"], kids[4][1], kids[1][1]["element"], inputs, outputs, origin])
    return found


class TensorRt(Chips):
    def parts(self, path):
        r, n = opened(path, "ns+tensorrt:")
        return r, n, records(r, n)

    def test_against_the_current_pparse(self):
        for path, old in zip(PATHS, asked(self, OLD, *PATHS)):
            r, n, parts = self.parts(path)
            root = dict(r.store.node(n).value.pairs)
            want = [[NAMES.get(a, a), b, c] for a, b, c in old["regions"]]
            if path.endswith("unknown.plan"):  # the rest is not given: where it ends is not known
                want = want[:1]
            self.assertEqual(regions(parts), want, path)
            header = {k: (v.hex() if isinstance(v, bytes) else v) for k, v in root.items() if k not in ("plan_offset", "tensorrt_version")}
            self.assertEqual(header, old["header"], path)
            self.assertEqual([[v["name"], v["type"], v["dtype_id"], v["shape"], v["dimensions_raw"], v["storage_array_raw"], *s] for k, v, s, _ in parts if k == "tensor"], old["tensors"], path)
            self.assertEqual([list(s) for k, _, s, _ in parts if k == "fatbin"], old["fatbins"], path)
            stream = [p for p in parts if p[0] == "array"]
            if old["layers"] is None:
                self.assertEqual(stream, [], path)
                continue
            self.assertEqual(layers(stream[0]), old["layers"], path)
            blobs = []
            todo = [stream[0]]
            while todo:
                node = todo.pop()
                blobs += [list(k[2]) for k in node[3] if k[0] == "blob"]
                todo += node[3]
            self.assertEqual(sorted(blobs), old["blobs"], path)
            self.assertEqual(all_errors(r, n) == [], old["complete"], path)

    def test_the_tree(self):
        _, _, parts = self.parts(PATHS[2])
        section = [p for p in parts if p[0] == "section"][0]
        self.assertEqual(section[1], {"name": "NAEL", "format": "pe"})
        self.assertEqual(section[3][0][0], "node")
        wrapper = parts[0]
        self.assertEqual((wrapper[0], wrapper[3][0][0]), ("wrapper", "node"))
        r, n = opened(PATHS[2], "ns+tensorrt:/NAEL")
        self.assertEqual(r.store.node(n).value.pairs[0], ("name", "NAEL"))

    def test_the_kernels(self):
        """Each array of bytes that is a kernel is opened with the parser of its code (yannt-1b9.5)."""
        r, n, parts = self.parts(BLOB)
        self.assertEqual(all_errors(r, n), [])
        found, todo = [], [parts[-1]]
        while todo:
            kind, value, _, below = todo.pop()
            if kind == "kernel":
                found.append((value.get("name"), value["count"], [b[0] for b in below]))
            todo += reversed(below)
        self.assertEqual([f[:2] for f in found], [(None, 1437), ("made_up_kernel", 1304), ("kernel_of_the_library", 1032)])
        self.assertEqual([bool(f[2]) for f in found], [True, True, False])

    def test_an_array_in_a_container(self):
        """Since 10.15 an array can have a container before the type of its numbers, and its count after both."""
        numbers = b"\x01\x80" + struct.pack("<HHHHQ3i", 0x8015, 1, 0x8007, 1, 3, 5, -6, 7)
        after = struct.pack("<HHi", 0x8007, 1, 9)
        body = struct.pack("<HH", 0x80BB, 1) + numbers + after + struct.pack("<H", ~0x80BB & 0xFFFF) + struct.pack("<HH", 0x8006, 1) + bytes.fromhex("8f8b8d8b")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.trt")
            with open(path, "wb") as f:
                f.write(b"ptrt" + struct.pack("<IQQ", 0, 0xE4, len(body)) + body)
            r, n, parts = self.parts(path)
            self.assertEqual(all_errors(r, n), [])
            inner = ("array", {"element": 0x8007, "count": 3, "container": 0x8015}, (28, 30), [("int", v, None, []) for v in (5, -6, 7)])
            self.assertEqual([p for p in parts if p[0] == "array"][0][3][0], ("array", {"tag": 0x80BB}, None, [inner, ("i32", 9, (58, 8), [])]))
            both(self, ["ns+tensorrt:"], [path], whole=True)

    def test_damaged(self):
        for path in (*PATHS, BLOB):
            damage(self, path, "ns+tensorrt:", 3)
        plan = data(PATHS[3])
        self.assertEqual(self.message(put(plan, 8, 1 << 62, "<Q"), "tensorrt"), "the directory of the plan does not fit in it")
        self.assertEqual(self.message(put(plan, 48, 1 << 60, "<Q"), "tensorrt"), "a section crosses the end of the plan or its directory")
        self.assertEqual(self.message(put(plan, 64, 104, "<Q"), "tensorrt"), "sections of the plan overlap")
        self.assertEqual(self.message(plan + b"more", "tensorrt", "unsupported"), "the file goes on after the plan")
        self.assertEqual(self.message(struct.pack("<i", 9) + b"{bad!!}" + b"ftrt" + bytes(8), "tensorrt"), "there is no plan where the wrapper ends")
        self.assertEqual(self.message(plan[:-1], "tensorrt", "truncated"), "the file ends before what the plan says")
        self.assertEqual(self.message(data(PATHS[4]), "tensorrt", "unsupported"), "the layout of this revision of a plan is not known")
        stream = data(PATHS[5])
        self.assertEqual(self.message(stream[:24] + b"\x00\x7f" + stream[26:], "tensorrt", "unsupported"), "a close of the stream has no open object")

    def test_both_hosts(self):
        both(self, ["ns+tensorrt:"], [*PATHS, BLOB], whole=True)


if __name__ == "__main__":
    unittest.main()
