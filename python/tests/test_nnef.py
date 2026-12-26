"""NNEF: the graph, how it is quantized and its tensors, against the current pparse."""

import os
import random
import struct
import unittest

from tests.old import number, records, values
from tests.test_formats import both, errors, opened, read
from tests.test_ncnn import Files
from tests.test_truncation import FIXTURES

GRAPH, QUANT, DATA, LEGACY = (os.path.join(FIXTURES, "nnef", n) for n in ("graph.nnef", "graph.quant", os.path.join("weights", "w.dat"), "legacy.dat"))
START = "version 1.0; graph g(x) -> (y) { "


def call(v):
    return {"op": v["op_type"], "arguments": [{k: x for k, x in a.items() if k == "value" or x is not None} for a in v["arguments"]], **({"dtype": v["dtype"]} if v["dtype"] else {})}


class Nnef(Files):
    def one(self, data, name="graph.nnef"):
        r, n = opened(self.file(data, name), "ns+nnef:")
        return number(r.store.node(n).value), records(r, n), [c for c, _ in errors(r, n)]

    def test_against_the_current_pparse(self):
        graph, data, legacy = values(self, "nnef:Nnef", GRAPH, DATA, LEGACY)
        r, n = opened(GRAPH, "ns+nnef:")
        self.assertEqual(number(r.store.node(n).value), {k: "graph" if k == "form" else graph[k] for k in ("form", "version", "name", "inputs", "outputs")})
        self.assertEqual([{k: v[k] for k in v} for _, v, _, _ in records(r, n)], [dict(call(v), outputs=v["outputs"]) for v in graph["nodes"]])
        for path, old in ((DATA, data), (LEGACY, legacy)):
            r, n = opened(path, "ns+nnef:")
            ((kind, v, span, _),) = records(r, n)
            self.assertEqual((v["dtype"], v["shape"], v["bits"], v["vendor"], v["item_type"], v["quantized"], span),
                             (old["type"], old["shape"], old["bits"], old["vendor"], old["item_type"], bool(old["quantized"]), (old["offset"], old["nbytes"])))
            self.assertEqual(read(r, path, "ns+nnef:/tensor"), b"\1\2")

    def test_the_quantization(self):
        self.assertEqual(self.one(open(QUANT).read(), "graph.quant"), ({"form": "quantization"}, [("entry", {
            "name": "w", "op": "zero_point_linear_quantize", "arguments": [{"name": "zero_point", "value": 2}, {"name": "scale", "value": [0.25, 0.5]}]}, (0, 69), [])], []))

    def test_the_text(self):
        head, found, bad = self.one("# first\nversion 1.0; extension KHR_enable_fragment_definitions, a;" .replace(",", "") + START[12:] + "[a, b] = split(x, axis=-1, ratios = [1, 2.5e1, .5], s = 'it\\'s;', t = (true, false)); # c\n c, d = f<real>(a); }\n# end\n")
        self.assertEqual((head["extensions"], bad, [v["outputs"] for _, v, _, _ in found]), (["KHR_enable_fragment_definitions", "a"], [], [["a", "b"], ["c", "d"]]))
        self.assertEqual([a["value"] for a in found[0][1]["arguments"]], [{"ref": "x"}, -1, [1, 25.0, 0.5], "it\\'s;", [True, False]])
        self.assertEqual((found[0][1]["results"], "results" in found[1][1], found[1][1]["dtype"]), ([[{"ref": "a"}, {"ref": "b"}]], False, "real"))
        self.assertEqual(self.one(START + "y = f(x); } what")[1][-1][0], "rest")

    def test_expressions(self):
        """The operators of appendix A.2, by how strongly they bind."""
        op = lambda o, *v: {"operator": o, "operands": list(v)}  # noqa: E731
        a, b, c = ({"ref": n} for n in "abc")
        for text, want in (
            ("a + b * c ^ 2", op("+", a, op("*", b, op("^", c, 2)))), ("a - b - c", op("-", op("-", a, b), c)), ("a-1", op("-", a, 1)), ("a -1.5 + b", op("+", op("-", a, 1.5), b)), ("(a + b) * c", op("*", op("+", a, b), c)),
            ("-1", -1), ("- a ^ -2.0", op("^", op("-", a), -2.0)), ("!a && b == c", op("&&", op("!", a), op("==", b, c))), ("a <= b", op("<=", a, b)), ("a in [1, 2] || b", op("in", a, op("||", [1, 2], b))),
            ("a if b else c if a else 0.0", {"if": b, "then": a, "else": {"if": a, "then": c, "else": 0.0}}), ("a[0]", {"of": a, "index": 0}), ("a[1:]", {"of": a, "from": 1, "to": None}), ("a[:b][c]", {"of": {"of": a, "from": None, "to": b}, "index": c}),
            ("[for i in range_of(a), j in b if i < 3 yield a[i] * j]", {"for": [{"name": "i", "in": {"op": "range_of", "arguments": [{"value": a}]}}, {"name": "j", "in": b}], "if": op("<", {"ref": "i"}, 3), "yield": op("*", {"of": a, "index": {"ref": "i"}}, {"ref": "j"})}),
            ("f<scalar>(a) + g(x = (1, 2), y = (b))", op("+", {"op": "f", "dtype": "scalar", "arguments": [{"value": a}]}, {"op": "g", "arguments": [{"name": "x", "value": [1, 2]}, {"name": "y", "value": b}]})), ("a < b", op("<", a, b)), ("[a] * 3", op("*", [a], 3)),
        ):
            with self.subTest(text):
                _, ((kind, v, _, _),), bad = self.one(START + "y = " + text + "; }")
                self.assertEqual((kind, v, bad), ("operation", {"value": want, "outputs": ["y"]}, []))

    def test_fragments(self):
        text = """version 1.0; extension KHR_enable_fragment_definitions KHR_enable_operator_expressions;
fragment prim<? = scalar>( x: tensor<?>, border: string = 'constant', pad: (integer,integer)[] = [] ) -> ( y: tensor<?>, z: tensor<>[] );
# a comment
fragment add_n( x: tensor<scalar>[] ) -> ( y: tensor<scalar> )
{
    y = x[0] + add_n(x[1:]) if length_of(x) > 0 else constant(shape = [1], value = [0.0]);
    a, b = prim<scalar>(y);
}
graph g(x) -> (y) { y = add_n([x, x]); }"""
        head, found, bad = self.one(text)
        self.assertEqual((head["name"], bad, [k for k, *_ in found]), ("g", [], ["fragment", "fragment", "operation"]))
        prim, add = found[0], found[1]
        self.assertEqual(prim[1], {"name": "prim", "generic": "scalar", "results": [{"name": "y", "type": "tensor<?>"}, {"name": "z", "type": "tensor<>[]"}],
                                   "parameters": [{"name": "x", "type": "tensor<?>"}, {"name": "border", "type": "string", "default": "constant"}, {"name": "pad", "type": "(integer,integer)[]", "default": []}]})
        self.assertEqual([(k, v["outputs"]) for k, v, *_ in add[3]], [("assignment", ["y"]), ("assignment", ["a", "b"])])
        self.assertEqual(sorted(add[3][0][1]["value"]), ["else", "if", "then"])
        self.assertEqual((add[3][1][1]["op"], add[3][1][1]["dtype"]), ("prim", "scalar"))
        both(self, [], [self.file(text, "graph.nnef")], whole=True)

    def test_damaged(self):
        for text, code in ((START + "y = f(x) }", "malformed"), (START + "y f(x); }", "malformed"), (START + "y = f(x; }", "malformed"), (START + "y = f(1.2.3); }", "malformed"), (START + "y = " + "[" * 100, "truncated"),
                           (START + "y = f(" + "[" * 100 + "]" * 100 + "); }", "malformed"), ("version 2.0; graph", "unsupported"), ("version 1.0; fragment f( x: tensor ) -> ( y: scalar );", "malformed"), ("version 1.0; fragment f( x: scalar ) -> ( y: scalar ) { y = x;", "truncated"), (START + "y = " + "-" * 100 + "x; }", "malformed"), (START + "y = " + "x + " * 100 + "x; }", "malformed"), (START + "y = x" + "[0]" * 100 + "; }", "malformed"), (START + "y = f(x) + ; }", "malformed"), ("version 1.0; what;", "malformed"), ("hello;", "malformed"),
                           (START + "y = f(" + "1," * 600000 + "1); }", "malformed")):
            with self.subTest(text[:60]):
                self.assertEqual(self.one(text)[2], [code])
        with open(DATA, "rb") as f:
            data = f.read()
        for at, word, code in ((8, 9, "malformed"), (12, 3, "malformed"), (4, 1 << 31, "malformed"), (44, 0, "malformed"), (40, 1, "malformed"), (0, 0x0002EF4E, "unsupported")):
            b = bytearray(data)
            struct.pack_into("<I", b, at, word)
            self.assertEqual(self.one(b, "a.dat")[2], [code])
        self.assertEqual(self.one(data + b"more!", "a.dat")[2], ["malformed"])
        rng = random.Random(1)
        with open(GRAPH, "rb") as f:
            data = f.read()
        for i in range(100):
            b = bytearray(data)
            b[rng.randrange(len(b))] = rng.randrange(256)
            self.one(b)  # it ends

    def test_both_hosts(self):
        both(self, [], [GRAPH, QUANT, DATA, LEGACY], whole=True)


if __name__ == "__main__":
    unittest.main()
