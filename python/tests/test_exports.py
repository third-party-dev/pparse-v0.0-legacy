"""What frameworks write for other programs, or for their own runtimes: DOT, TVM, Espresso, NNabla's NNB, and the weights of BigDL and Deeplearning4j. Against the current pparse."""

import os
import struct
import unittest

from tests.old import asked, number, records
from tests.test_formats import both, errors, opened
from tests.test_ncnn import Files
from tests.test_truncation import FIXTURES


def there(folder, *names):
    return [os.path.join(FIXTURES, folder, n) for n in names]


def all_errors(r, n):
    return errors(r, n) + [e for c in r.store.children(n) for e in all_errors(r, c)]


def damage(test, path, ns, step):
    with open(path, "rb") as f:
        data = f.read()
    for i in range(0, len(data), step):
        opened(test.file(data[:i] + bytes([data[i] ^ 0xFF]) + data[i + 1 :], "a.x"), ns)


class Dot(Files):
    PATHS = there("dot", "fx.dot", "grammar.dot", "onnx.dot", "undirected.gv")
    OLD = """
def ask(p):
    from thirdparty.pparse.view.dot import Dot
    v = Dot(tolerant=False).open_fpath(p).root_node().value
    return {k: v[k] for k in ("strict", "directed", "name", "nodes", "edges", "subgraphs")}
"""

    def ends(self, kids):
        """The nodes that each end of a chain stands for."""
        return [[k[1]["name"]] if k[0] == "node" else sorted(self.inside(k[3])) for k in kids if k[0] in ("node", "subgraph")]

    def inside(self, kids):
        out = set()
        for i, (kind, value, _, below) in enumerate(kids):
            if kind == "node":
                out.add(value["name"])
            elif kind == "subgraph":
                out |= self.inside(below)
            elif kind == "edges":
                out |= {n for e in self.ends(below) for n in e}
        return out

    def walk(self, kids, nodes, edges, names):
        for i, (kind, value, _, below) in enumerate(kids):
            if kind == "node":
                nodes[value["name"]] = True
            elif kind == "subgraph":
                names.append(value["name"])
                self.walk(below, nodes, edges, names)
            elif kind == "edges":
                ends = ([sorted(self.inside(kids[i - 1][3]))] if value else []) + self.ends(below)
                for a, b in zip(ends, ends[1:]):
                    edges += [(x, y) for x in a for y in b]
                for e in ends:
                    nodes.update(dict.fromkeys(e))
                self.walk([k for k in below if k[0] == "subgraph"], nodes, edges, names)

    def test_against_the_current_pparse(self):
        for path, old in zip(self.PATHS, asked(self, self.OLD, *self.PATHS)):
            r, n = opened(path, "ns+dot:")
            self.assertEqual(errors(r, n), [])
            root, nodes, edges, names = number(r.store.node(n).value), {}, [], []
            self.assertEqual(root, {k: old[k] for k in root}, path)
            self.walk(records(r, n), nodes, edges, names)
            self.assertEqual(sorted(nodes), sorted(x["id"] for x in old["nodes"]), path)
            theirs = [(e["source"], e["target"]) for e in old["edges"]]
            self.assertEqual(sorted(set(edges)) if root["strict"] else sorted(edges), sorted(theirs), path)
            self.assertEqual([x for x in names if x], [s["name"] for s in old["subgraphs"] if s["name"]], path)

    def test_statements(self):
        text = b'/* a */ digraph { # no\n"a\\"b" + "c" [x=1, y; z=<<i>d</i>>]; rankdir = LR a:p:n -> {b c} -> d [w=-.5] }  digraph { ignored }'
        r, n = opened(self.file(text, "a.gv"), "ns+dot:")
        node, attribute, chain = records(r, n)
        self.assertEqual(node[1], {"name": 'a"bc', "attributes": {"x": "1", "y": "", "z": "<<i>d</i>>"}})
        self.assertEqual(attribute[1:3], ({"name": "rankdir", "value": "LR"}, (text.index(b"rankdir"), 12)))
        self.assertEqual([(k, v) for k, v, _, _ in chain[3]], [("node", {"name": "a", "port": "p:n"}), ("subgraph", {"name": None}), ("node", {"name": "d"}), ("attributes", {"w": "-.5"})])
        self.assertEqual(r.store.node(n).span.length, text.index(b"}  digraph") + 1)

    def test_what_is_wrong(self):
        for text, code in ((b"digraph { a -- b }", "malformed"), (b"graph { a -> b }", "malformed"), (b"digraph { a [x", "truncated"), (b"digraph { \x01 }", "malformed"), (b"digraph {" + b"{" * 300, "limit"), (b'digraph { a [x="' + b"y" * (3 << 20), "limit")):
            r, n = opened(self.file(text, "a.dot"), "ns+dot:")
            self.assertEqual([c for c, _ in errors(r, n)], [code], text[:30])
        damage(self, self.PATHS[1], "ns+dot:", 5)

    def test_paths(self):
        both(self, ["ns+dot:/x"], [self.PATHS[0]])


class Tvm(Files):
    PARAMS, MODERN, PROGRAM = there("tvm", "legacy.params", "modern.params", "constant.ro")
    LIBRARY, BLOB = there("tvm", "legacy.so", "legacy.mblob")
    OLD = """
def ask(p):
    from thirdparty.pparse.view.tvm import Tvm
    v = Tvm(tolerant=False).open_fpath(p)
    out = {"tensors": [[t.name, t.get_type(), t.get_shape(), t.record["offset"], t.record["nbytes"]] for t in v.tensors()]}
    if p.endswith(".ro"):
        g = v.graph()
        out.update(functions=g["functions"], code=[[i["op_type"], i["operands"]] for i in g["instructions"]])
    return out
"""

    def tensors(self, kids):
        return [[v["name"], v["dtype"], v["shape"], *at] for k, v, at, _ in kids if k == "tensor"]

    def test_against_the_current_pparse(self):
        paths = [self.PARAMS, self.MODERN, self.PROGRAM]
        for path, old in zip(paths, asked(self, self.OLD, *paths)):
            r, n = opened(path, "ns+tvm:")
            self.assertEqual(errors(r, n), [])
            lists = {v: kids for _, v, _, kids in records(r, n)}
            mine = self.tensors(lists.get("tensors", []) + lists.get("constants", []))
            self.assertEqual([m[1:] if path.endswith(".ro") else m for m in mine], [t[1:] if path.endswith(".ro") else t for t in old["tensors"]])
        self.assertEqual([[v["name"], v["start"], v["end"], v["arguments"], v["registers"], v["parameters"]] for _, v, _, _ in lists["functions"]], [[f[k] for k in ("name", "start", "end", "num_args", "registers", "param_names")] for f in old["functions"]])
        self.assertEqual([[v["op"], v["operands"]] for _, v, _, _ in lists["instructions"]], old["code"])

    def test_a_library(self):
        r, n = opened(self.LIBRARY, "ns+elf:/__tvm_dev_mblob#ns+tvm:")
        lists = {v: kids for _, v, _, kids in records(r, n)}
        self.assertEqual([m[1] for m in lists["modules"]], [{"kind": "GraphExecutorFactory", "name": "default"}, {"kind": "_lib"}, {"kind": "_import_tree", "rows": [0, 1, 1], "children": [1]}])
        self.assertEqual([t[:3] for t in self.tensors(lists["tensors"])], [["p0", "F32", [2, 3]]])
        with open(self.BLOB, "rb") as f, open(there("tvm", "legacy.json")[0], "rb") as g:
            blob, graph = f.read(), g.read()
        (_, _, at, _), = lists["graphs"]
        base = r.store.node(n).span.offset
        self.assertEqual(blob[at[0] - base : at[0] - base + at[1]], graph)

    def test_other_modules_and_versions(self):
        text = lambda s: struct.pack("<Q", len(s)) + s  # noqa: E731
        body = struct.pack("<Q", 2) + text(b"_lib") + text(b"cuda") + b"code of some length"
        r, n = opened(self.file(struct.pack("<Q", len(body)) + body, "a.x"), "ns+tvm:")
        self.assertEqual([c for c, _ in all_errors(r, n)], ["unsupported"])
        with open(self.PROGRAM, "rb") as f:
            data = f.read()
        r, n = opened(self.file(data.replace(b"0.14", b"0.15"), "a.ro"), "ns+tvm:")
        self.assertEqual(([c for c, _ in errors(r, n)], number(r.store.node(n).value)["version"]), (["unsupported"], "0.15"))
        for path in (self.PARAMS, self.PROGRAM, self.BLOB):
            damage(self, path, "ns+tvm:", 3 if path != self.BLOB else 17)

    def test_paths(self):
        for path, name in ((self.PARAMS, "ns+tvm:/p0"), (self.LIBRARY, "ns+elf:/__tvm_dev_mblob#ns+tvm:/p0"), (self.PROGRAM, "ns+tvm:/main")):
            both(self, [name], [path])


class Espresso(Files):
    WEIGHTS = there("espresso", "model.espresso.weights")[0]

    def test_against_the_current_pparse(self):
        old = asked(self, """
def ask(p):
    from thirdparty.pparse.view.espresso import _Part
    v = _Part("weights", tolerant=False).open_fpath(p)
    return [[str(b["key"]), b["offset"], b["size"]] for b in v.root_node().value["blobs"]]
""", self.WEIGHTS)[0]
        r, n = opened(self.WEIGHTS, "ns+espresso:")
        self.assertEqual([[v["name"], *at] for _, v, at, _ in records(r, n)], old)
        both(self, ["ns+espresso:/3"], [self.WEIGHTS])

    def test_what_is_wrong(self):
        with open(self.WEIGHTS, "rb") as f:
            data = f.read()
        for at, n in ((0, 1 << 62), (16, 1 << 62), (0, 1 << 19)):
            r, root = opened(self.file(data[:at] + struct.pack("<Q", n) + data[at + 8 :], "a.x"), "ns+espresso:")
            self.assertEqual(len(errors(r, root)), 1)
        r, root = opened(self.file(b"pbze" + bytes(40), "a.net"), "ns+espresso:")
        self.assertEqual([c for c, _ in errors(r, root)], ["unsupported"])


class Nnb(Files):
    PATHS = there("nnabla", "model.nnb", "int16.nnb", "sign.nnb", "functions.nnb")

    def test_against_the_current_pparse(self):
        old = asked(self, """
def ask(p):
    from thirdparty.pparse.view.nnabla import Nnabla
    v = Nnabla(tolerant=False).open_fpath(p)
    r = v.root_node().value
    return {"variables": [[x["name"], x["shape"], x["type"], x["fp_pos"], x.get("buffer"), x.get("offset"), x["nbytes"] if "offset" in x else None] for x in r["variables"]],
            "functions": [[x["type_id"], x["implementation"], x["inputs"], x["outputs"], x.get("arguments") or {}, x["offset"]] for x in r["functions"]],
            "ops": [n["op_type"] for n in v.graphs()[0]["nodes"]], **{k: r[k] for k in ("buffers", "inputs", "outputs")}}
""", *self.PATHS)
        for path, want in zip(self.PATHS, old):
            r, n = opened(path, "ns+nnb:")
            lists = {v: kids for _, v, _, kids in records(r, n)}
            mine = [[v["name"], v["shape"], v["dtype"], v["fp_pos"], v.get("buffer"), *(at or (None, None))] for _, v, at, _ in lists["variables"]]
            self.assertEqual(mine, want["variables"], path)
            mine = [[v["type_id"], v["implementation"], v["inputs"], v["outputs"], v.get("arguments", {}), at[0]] for _, v, at, _ in lists["functions"]]
            self.assertEqual(mine, want["functions"], path)
            self.assertEqual([v["type"] or "op_%d" % v["type_id"] for _, v, _, _ in lists["functions"]], want["ops"])
            for k in ("buffers", "inputs", "outputs"):
                self.assertEqual([v for _, v, _, _ in lists[k]], want[k])

    def test_what_is_wrong(self):
        r, n = opened(self.PATHS[3], "ns+nnb:")
        self.assertEqual([c for c, _ in all_errors(r, n)], ["malformed", "unsupported"])
        for path in self.PATHS[:2]:
            damage(self, path, "ns+nnb:", 3)

    def test_paths(self):
        both(self, ["ns+nnb:/1"], [self.PATHS[0]])


class Weights(Files):
    BIGDL = there("bigdl", "weight")[0]
    ARRAY = there("dl4j", "CustomLayerExample_Output_100b6_double.bin")[0]

    def test_bigdl(self):
        old = asked(self, """
def ask(p):
    from thirdparty.pparse.view.bigdl import BigDLWeights
    v = BigDLWeights(tolerant=False).open_fpath(p).root_node().value
    return [[str(s["id"]), s["type"], s["count"], s["offset"], s["nbytes"]] for s in v["storages"].values()], v["digest_offset"]
""", self.BIGDL)[0]
        r, n = opened(self.BIGDL, "ns+bigdl_weights:")
        *storages, checksum = records(r, n)
        self.assertEqual([[[v["name"], v["dtype"], v["count"], *at] for _, v, at, _ in storages], checksum[2][0] - 4], old)
        damage(self, self.BIGDL, "ns+bigdl_weights:", 1)
        both(self, ["ns+bigdl_weights:/23"], [self.BIGDL])

    def test_nd4j(self):
        old = asked(self, """
def ask(p):
    from thirdparty.pparse.lazy.dl4j.meta import parse_array_header
    return parse_array_header(open(p, "rb").read())
""", self.ARRAY)[0]
        r, n = opened(self.ARRAY, "ns+nd4j:")
        ((_, v, at, _),), root = records(r, n), number(r.store.node(n).value)
        self.assertEqual((v["dtype"], v["type"], v["shape"], v["count"], v["order"], at, root["allocation"], root["strides"]), (old["dtype"], old["type"], old["shape"], old["count"], old["order"], (old["data_offset"], old["count"] * old["elem_size"]), old["alloc"], old["stride"]))
        damage(self, self.ARRAY, "ns+nd4j:", 1)
        both(self, ["ns+nd4j:/data"], [self.ARRAY])


if __name__ == "__main__":
    unittest.main()
