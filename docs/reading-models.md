# Reading models: tensor shapes, weights and graphs

How to get three things out of each model format that pparse reads: the **shape** of a tensor, its **weights**, and the
**graph** of the model. Each format has the `pparse` command and the same in Python. The files are the ones in
`fixtures/`, and every output below was printed by the command or code above it.

## What each format holds

| Format | Files | Path | Shape | Weights | Graph |
|---|---|---|---|---|---|
| [Safetensors](#safetensors) | `.safetensors`, `.safetensors.index.json` | `ns+safetensors`, `ns+safetensors-index` | yes | yes | not in the file |
| [PyTorch](#pytorch) | `.pt`, `.pth` | `ns+pytorch` | yes | yes | not in the file; a saved module has its tree of modules |
| [GGUF](#gguf) | `.gguf` | `ns+gguf` | yes | yes, quantized ones as raw blocks | not in the file; metadata names the architecture |
| [NumPy](#numpy) | `.npy`, `.npz` | `ns+numpy`, `ns+npz` | yes | yes | not in the file |
| [ONNX](#onnx) | `.onnx` | `ns+onnx` | yes | yes, also from external data files | yes: nodes |
| [TensorFlow Lite](#tensorflow-lite) | `.tflite` | `ns+tflite` | yes | yes | yes: operators, by subgraph |
| [Keras](#keras) | `.keras`, `.h5`, `.weights.h5`, `.weights.json` | `ns+keras` | yes | yes | as JSON: the layers of the configuration |
| [HDF5](#hdf5) | `.h5`, `.hdf5` | `ns+hdf5` | yes | yes | not in the file |

"Not in the file" is about the format, not about pparse: those files hold named arrays, and the code that connects them is
elsewhere. TorchScript code and `.pt2` files are not read.

## Setup

Run everything from `packages/ppnxt`, after `just pparse-test` or a release build. The plugins are in
`rust/target/release`; ONNX and TFLite also need their schemas, in `bundles`.

```sh
export PPARSE_PLUGINS=rust/target/release:bundles
export PATH=$PWD/rust/target/release:$PATH
```

An object is named by a path: the file, then `#ns+FORMAT:/NAME`. `pparse get PATH` prints it, and
`pparse get PATH --bytes` writes its bytes. Only what the path goes through is loaded. A `#`, `%` or `?` in a name is written
`%23`, `%25` or `%3F`. All rules are in [spec/unipath.md](../spec/unipath.md).

A line of output reads like this:

```text
tensor @1:120+8 = 40003([["name", "a"], ["dtype", "F32"], ["shape", [2]], ...])
|      |          |
|      |          the value; 40003([...]) is a map, as a list of keys and values
|      where the bytes are: source 1 (the file), offset 120, 8 bytes
the kind of node
```

### The Python helper

The Python examples use this file. Save it as `ppload.py` in `packages/ppnxt` and run the examples there. It needs numpy.

```python
import sys
from urllib.parse import quote

import numpy as np

sys.path.insert(0, "python")
from thirdparty.pparse import cbor
from thirdparty.pparse.discovery import Discovery
from thirdparty.pparse.driver import Driver
from thirdparty.pparse.handle import Missing, NodeHandle, Unloaded
from thirdparty.pparse.scanner import ScanPolicy
from thirdparty.pparse.sources import SourceSet
from thirdparty.pparse.store import Store
from thirdparty.pparse.unipath import Resolver

plugins, unavailable = Discovery().add_directory("rust/target/release").add_directory("bundles").scan().plugin_set()
store, sources = Store(), SourceSet()
driver = Driver(store, plugins, sources, ScanPolicy())


def _open(path):
    source = sources.add_file(store, path)
    return source, sources.length(source)


resolver = Resolver(driver, _open)


def plain(x):
    """What pparse gives, as dicts, lists and scalars. Long byte strings stay a ``Span``."""
    if isinstance(x, Unloaded):
        x = driver.handle(x.ref)
    if isinstance(x, NodeHandle):
        if store.kind_of(x.ref) == "object":
            return {k: plain(x.value(k)) for k in x.keys()}
        return [plain(v) for at in range(0, x.len(), 1000) for v in x.values(start=at, count=1000)]
    if isinstance(x, cbor.PairMap):
        return {k: plain(v) for k, v in x.pairs}
    if isinstance(x, list):
        return [plain(v) for v in x]
    return x.value if isinstance(x, cbor.Float) else x


def info(path):
    """The value of one object: for a tensor its name, dtype, shape and so on."""
    return plain(store.node(resolver.node(path)).value)


def tree(path):
    """A document or a part of one (JSON, the messages of a model) as Python data."""
    h = resolver.get(path)
    if store.kind_of(h.ref) not in ("object", "array"):
        try:
            h = h.content()  # what was parsed from it
        except Missing:
            h = h.value()
    return plain(h)


def tensors(path):
    """The value of every tensor in a model, in file order. No weights are read."""
    nodes = store.children(resolver.node(path))
    for n in nodes:
        if store.kind_of(n) == "array":
            driver.handle(n).len()  # loads it
            if store.node(n).value == "tensors":  # the list that ONNX and TFLite models have
                nodes = store.children(n)
    return [plain(store.node(n).value) for n in nodes if store.kind_of(n) == "tensor"]


def raw(path):
    """The bytes of an object."""
    return b"".join(resolver.pieces(resolver.data(resolver.resolve(path))))


DTYPES = {
    "F64": "f8", "F32": "f4", "F16": "f2", "I64": "i8", "I32": "i4", "I16": "i2", "I8": "i1",
    "U64": "u8", "U32": "u4", "U16": "u2", "U8": "u1", "BOOL": "?", "C64": "c8",
    # PyTorch's own names
    "float64": "f8", "float32": "f4", "float16": "f2", "int64": "i8", "int32": "i4", "int16": "i2", "int8": "i1",
    "uint64": "u8", "uint32": "u4", "uint16": "u2", "uint8": "u1", "bool": "?", "complex64": "c8", "complex128": "c16",
}


def array(path, big_endian=False):
    """The weights of a tensor as a numpy array."""
    t, data = info(path), raw(path)
    order = ">" if big_endian or t.get("byte_order") == "big" else "<"
    if t["dtype"] in ("BF16", "bfloat16"):  # numpy has none: the upper half of a float32
        return (np.frombuffer(data, order + "u2").astype("u4") << 16).view("f4").reshape(t["shape"])
    if "descr" not in t and t["dtype"] not in DTYPES:
        raise TypeError("no numpy type for %s: use raw()" % t["dtype"])
    flat = np.frombuffer(data, t["descr"] if "descr" in t else order + DTYPES[t["dtype"]])
    if t.get("stride") is not None and flat.size:  # PyTorch: a view of its storage
        return np.lib.stride_tricks.as_strided(flat, t["shape"], [s * flat.itemsize for s in t["stride"]], writeable=False)
    return flat.reshape(t["shape"], order="F" if t.get("fortran_order") else "C")
```

Start each session with it:

```python
from ppload import *
```

## Safetensors

### Shape

```console
$ pparse get 'fixtures/model.safetensors#ns+safetensors:/a'
tensor @1:120+8 = 40003([["name", "a"], ["dtype", "F32"], ["shape", [2]], ["data_offsets", [0, 8]], ["nbytes", 8]])
```

All tensors of the file:

```python
for t in tensors("fixtures/model.safetensors"):
    print(t["name"], t["dtype"], t["shape"])
```

```text
a F32 [2]
b I8 [2]
```

### Weights

```console
$ pparse get 'fixtures/model.safetensors#ns+safetensors:/a' --bytes | od -A d -t f4
0000000       1.0000000       2.0000000
0000008
```

```python
print(array("fixtures/model.safetensors#ns+safetensors:/a"))
```

```text
[1. 2.]
```

### A model in several files

Give the index. The path goes on in the file that has the tensor, and only that one is opened.

```console
$ pparse get 'fixtures/model.safetensors.index.json#ns+safetensors-index:/b'
tensor @2:64+1 = 40003([["name", "b"], ["dtype", "I8"], ["shape", [1]], ["data_offsets", [0, 1]], ["nbytes", 1]])
```

```python
index = "fixtures/model.safetensors.index.json#ns+safetensors-index:/"
for name in tree("fixtures/model.safetensors.index.json#ns+json:/weight_map"):
    print(name, info(index + quote(name))["shape"], array(index + quote(name)))
```

```text
a [1] [1]
b [1] [2]
```

### Graph

There is none in the file. The names of the tensors (`model.layers.0.mlp.weight`) show the layers, and the `config.json` beside
the file names the architecture.

## PyTorch

### Shape

```console
$ pparse get 'fixtures/torch-sd.pt#ns+pytorch:/embed.weight'
tensor @1:756+24 = 40003([["name", "embed.weight"], ["dtype", "float32"], ["shape", [2, 3]], ["stride", [3, 1]], ["storage_offset", 0], ["storage_key", "0"], ["storage_numel", 6], ["location", "cpu"], ["itemsize", 4], ["nbytes", 24], ["requires_grad", false]])
```

```python
for t in tensors("fixtures/torch-sd.pt"):
    print(t["name"], t["dtype"], t["shape"], "stride", t["stride"])
```

```text
embed.weight float32 [2, 3] stride [3, 1]
layers.0.w float32 [3, 4] stride [4, 1]
layers.0.w_t float32 [4, 3] stride [1, 4]
layers.0.tail float32 [4] stride [1]
h float16 [4] stride [1]
ids int64 [3] stride [1]
mask bool [3] stride [1]
```

A name is the path through the saved object, so in a checkpoint with other things in it the names begin with a key like
`model_state_dict.`.

### Weights

The bytes are the part of the storage that the tensor covers. If the stride is not the usual one, as for a tensor that was
saved transposed, they are **not** in the order of the shape. `array` puts them in order:

```python
path = "fixtures/torch-sd.pt#ns+pytorch:/"
print(array(path + "embed.weight"))
print("same storage order:", np.frombuffer(raw(path + "layers.0.w_t"), "<f4")[:4], "as an array:")
print(array(path + "layers.0.w_t"))
```

```text
[[0. 1. 2.]
 [3. 4. 5.]]
same storage order: [0. 1. 2. 3.] as an array:
[[ 0.  4.  8.]
 [ 1.  5.  9.]
 [ 2.  6. 10.]
 [ 3.  7. 11.]]
```

### Graph

A `state_dict` has no graph. A module saved whole (`torch.save(model)`) has its tree of modules in the pickle, which
pparse reads without running it. That gives the class of each module, not the order they are called in:

```python
def modules(obj, name=""):
    """The modules in a pickled one: BUILD(NEWOBJ(class, arguments), state)."""
    (new, state) = obj
    print(name or "(top)", "=", new[0]["module"] + "." + new[0]["name"])
    children = state["_modules"]
    for key, child in children.items() if isinstance(children, dict) else ():  # an empty one is a list, the call
        modules(child, (name + "." + key).lstrip("."))


modules(tree("fixtures/torch-module.pt#ns+pytorch:/torch-module/data.pkl"))
```

```text
(top) = torch.nn.modules.linear.Linear
fc = torch.nn.modules.linear.Linear
```

## GGUF

### Shape

`shape` is as numpy has it, with the outermost dimension first. `dims` is the order in the file, which is the reverse.

```console
$ pparse get 'fixtures/plain.gguf#ns+gguf:/blk.0.attn_q.weight'
tensor @1:1088+24 = 40003([["name", "blk.0.attn_q.weight"], ["dtype", "F32"], ["ggml_type", 0], ["dims", [3, 2]], ["shape", [2, 3]], ["offset", 64], ["nbytes", 24]])
```

```python
for t in tensors("fixtures/plain.gguf"):
    print(t["name"], t["dtype"], t["shape"])
```

```text
token_embd.weight Q4_0 [2, 32]
blk.0.attn_q.weight F32 [2, 3]
output F16 [5]
```

### Weights

(Every byte of this tensor is 2 in the fixture, hence the odd numbers.)

```python
print(array("fixtures/plain.gguf#ns+gguf:/blk.0.attn_q.weight"))
```

```text
[[9.551468e-38 9.551468e-38 9.551468e-38]
 [9.551468e-38 9.551468e-38 9.551468e-38]]
```

A quantized tensor is given as it is stored. pparse does not dequantize it:

```python
q = "fixtures/plain.gguf#ns+gguf:/token_embd.weight"
print(info(q)["dtype"], info(q)["shape"], len(raw(q)), "bytes")
```

```text
Q4_0 [2, 32] 36 bytes
```

In a big-endian file, which the root says, pass `big_endian=True`:

```python
big = info("fixtures/big-endian.gguf#ns+gguf:/")["byte_order"] == "big"
for t in tensors("fixtures/big-endian.gguf"):
    print(t["name"], array("fixtures/big-endian.gguf#ns+gguf:/" + quote(t["name"]), big_endian=big))
```

```text
t [16843009 16843009 16843009 16843009]
```

### Graph

There is none in the file. The metadata names the architecture (and in a real model its sizes, such as
`llama.block_count`), and the names of the tensors give the blocks:

```console
$ pparse get 'fixtures/plain.gguf#ns+gguf:/general.architecture'
metadata @1:64+5 = 40003([["name", "general.architecture"], ["type", "string"], ["value", "llama"]])
```

## NumPy

### Shape

A `.npy` file does not name its array, so it is always called `data`:

```console
$ pparse get 'fixtures/matrix.npy#ns+numpy:/data'
tensor @1:128+24 = 40003([["name", "data"], ["dtype", "F32"], ["descr", ">f4"], ["shape", [2, 3]], ["fortran_order", true], ["itemsize", 4], ["nbytes", 24]])
```

In a `.npz` file, name the member first:

```console
$ pparse get 'fixtures/sample.npz#ns+npz:/a.npy#ns+numpy:/data'
tensor @2:128+8 = 40003([["name", "data"], ["dtype", "I32"], ["descr", "<i4"], ["shape", [2]], ["fortran_order", false], ["itemsize", 4], ["nbytes", 8]])
```

### Weights

```python
print(array("fixtures/matrix.npy#ns+numpy:/data"))
print(array("fixtures/sample.npz#ns+npz:/a.npy#ns+numpy:/data"))
```

```text
[[0. 1. 2.]
 [3. 4. 5.]]
[1 2]
```

The first array is big-endian and in Fortran order; `descr` and `fortran_order` say so, and `array` uses them. An array of
Python objects has no bytes: its pickle is parsed instead, and never run.

### Graph

There is none in the file.

## ONNX

### Shape

The initializers of the main graph are listed by name:

```console
$ pparse get 'fixtures/plain.onnx#ns+onnx:/w/0'
tensor @1:385+36 = 40003([["name", "w/0"], ["dtype", "F32"], ["onnx_type", 1], ["shape", [3, 3]], ["nbytes", 36], ["stored", "raw_data"]])
```

```python
for t in tensors("fixtures/plain.onnx"):
    print(t["name"], t["dtype"], t["shape"], t["stored"])
```

```text
w/0 F32 [3, 3] raw_data
shape I64 [2] int64_data
typed F32 [2, 2] float_data
doubles F64 [1] double_data
words STRING [2] string_data
four I4 [3] int32_data
scalar BOOL [] int32_data
none F16 [0, 4] raw_data
graph U16 [2048] raw_data
sparse F32 [2] raw_data
sparse.indices I64 [2] raw_data
```

The inputs and outputs of a model have a shape too, in the graph. A dimension can be a name:

```python
def value_info(v):
    dims = v["type"]["tensor_type"]["shape"].get("dim", [])
    return v["name"], [d.get("dim_value", d.get("dim_param")) for d in dims]


for v in tree("fixtures/plain.onnx#ns+onnx:/graph/input"):
    print("input", *value_info(v))
for v in tree("fixtures/plain.onnx#ns+onnx:/graph/output"):
    print("output", *value_info(v))
```

```text
input x ['batch', 3]
output y ['batch', 3]
```

### Weights

```python
print(array("fixtures/plain.onnx#ns+onnx:/w/0"))
```

```text
[[0. 1. 2.]
 [3. 4. 5.]
 [6. 7. 8.]]
```

Weights in another file are read from there, with the same path:

```console
$ pparse get 'fixtures/external.onnx#ns+onnx:/a' --bytes | od -A d -t f4
0000000               0       1.0000000       2.0000000       3.0000000
0000016       4.0000000       5.0000000
0000024
```

Small integer tensors are often stored as `int64_data` or `int32_data`, one number at a time. They have no bytes of their own
in the file (`it has no bytes of its own`), and their numbers are in the tree:

```python
for t in tree("fixtures/plain.onnx#ns+onnx:/graph/initializer"):
    if "int64_data" in t:
        print(t["name"], t["dims"], t["int64_data"])
```

```text
shape [2] [-1, 3]
```

### Graph

```console
$ pparse get 'fixtures/plain.onnx#ns+onnx:/graph/node/0'
object @1:15+31
  member = "input"
    array
      string @1:17+1 = "x"
      string @1:20+3 = "w/0"
  member = "output"
    array
      string @1:25+1 = "h"
  member = "name"
    string @1:28+3 = "mul"
  member = "op_type"
    string @1:33+6 = "MatMul"
  member = "doc_string"
    string @1:41+5 = "über"
```

Nodes are connected by the names of their inputs and outputs:

```python
nodes = tree("fixtures/plain.onnx#ns+onnx:/graph/node")
weights = {t["name"] for t in tensors("fixtures/plain.onnx")}
made_by = {out: i for i, n in enumerate(nodes) for out in n.get("output", [])}

for i, n in enumerate(nodes):
    print(i, n["op_type"], n.get("name", ""), "->", n.get("output", []))
    for x in n.get("input", []):
        if x == "":
            print("    (input left out)")
        elif x in made_by:
            print("   ", x, "from node", made_by[x])
        else:
            print("   ", x, "weight" if x in weights else "input of the graph")
```

```text
0 MatMul mul -> ['h']
    x input of the graph
    w/0 weight
1 If if -> ['b']
    c input of the graph
2 Custom  -> ['y']
    h from node 0
    (input left out)
    b from node 1
```

The branches of an `If` or the body of a `Loop` are graphs inside the attributes of the node:

```python
for a in nodes[1]["attribute"]:
    print(a["name"], [n["op_type"] for n in a["g"]["node"]])
```

```text
else_branch ['Constant']
then_branch ['Constant']
```

## TensorFlow Lite

### Shape

```console
$ pparse get 'fixtures/tiny.tflite#ns+tflite:/w'
tensor @1:1436+16 = 40003([["name", "w"], ["subgraph", 0], ["index", 2], ["dtype", "F32"], ["tflite_type", 0], ["shape", [1, 4]], ["buffer", 1], ["nbytes", 16]])
```

```python
for t in tensors("fixtures/tiny.tflite"):
    print(t["subgraph"], t["index"], t["name"], t["dtype"], t["shape"])
```

```text
0 0 cond BOOL [1]
0 1 x F32 [1, 4]
0 2 w F32 [1, 4]
0 3 y F32 [1, 4]
0 4 q I8 [2, 2]
0 5 n4 I4 [3]
0 6 z F32 [1, 4]
1 0 a F32 [1, 4]
1 1 b F32 [1, 4]
2 0 a F32 [1, 4]
2 1 b F32 [1, 4]
```

Subgraphs can use the same name. Without a choice you get the last one; `?id.subgraph=1` chooses:

```console
$ pparse get 'fixtures/tiny.tflite#ns+tflite:/a?id.subgraph=1'
tensor = 40003([["name", "a"], ["subgraph", 1], ["index", 0], ["dtype", "F32"], ["tflite_type", 0], ["shape", [1, 4]], ["buffer", 0], ["nbytes", 16]])
```

### Weights

```python
print(array("fixtures/tiny.tflite#ns+tflite:/w"))
```

```text
[[1. 2. 3. 4.]]
```

Tensors that are computed, such as `y`, have a shape but no bytes. The scale and zero point of a quantized tensor are in its
table:

```python
print(tree("fixtures/tiny.tflite#ns+tflite:/subgraphs/0/tensors/4/quantization"))
```

```text
{'scale': [0.5, 0.25], 'zero_point': [0, 1], 'quantized_dimension': 0}
```

### Graph

Each subgraph has its operators, whose inputs and outputs are positions in its list of tensors (-1 is an input left out). The
kind of operator is a number in `operator_codes`. A field that has its default value is not in the file, so read
fields with `.get`:

```python
OPS = {0: "ADD", 32: "CUSTOM", 118: "IF"}  # BuiltinOperator in TFLite's schema.fbs has all of them

codes = tree("fixtures/tiny.tflite#ns+tflite:/operator_codes")
for g, graph in enumerate(tree("fixtures/tiny.tflite#ns+tflite:/subgraphs")):
    names = [t.get("name", "") for t in graph["tensors"]]
    show = lambda ids: [names[i] if i >= 0 else None for i in ids]
    print("subgraph", g, graph.get("name"), show(graph["inputs"]), "->", show(graph["outputs"]))
    for op in graph["operators"]:
        code = codes[op.get("opcode_index", 0)]
        number = max(code.get("builtin_code", 0), code.get("deprecated_builtin_code", 0))
        kind = code.get("custom_code") or OPS.get(number, number)
        print("   ", kind, show(op.get("inputs", [])), "->", show(op.get("outputs", [])))
```

```text
subgraph 0 main ['cond', 'x'] -> ['z']
    ADD ['x', 'w'] -> ['y']
    IF ['cond', 'y'] -> ['z']
subgraph 1 then ['a'] -> ['b']
    MyOp ['a'] -> ['b']
subgraph 2 else ['a'] -> ['b']
    MyOp ['a'] -> ['b']
```

That lists the operators, each with positions of tensors. To connect them, look up which operator makes each tensor: an edge is a
tensor that is an output of one node and an input of another. With the inputs, weights and outputs of the graph as nodes
too, every node has something in (except the roots) and something out (except the leaves):

```python
def graph(path, subgraph=0):
    """{node: {"in": [(tensor, node)], "out": [(tensor, node)]}} of one subgraph."""
    codes = tree(path + "#ns+tflite:/operator_codes")
    g = tree(path + "#ns+tflite:/subgraphs/%d" % subgraph)
    names = [t.get("name", "") for t in g["tensors"]]
    operators, nodes, source = [], {}, {}

    def node(name):
        return nodes.setdefault(name, {"in": [], "out": []}) and name

    def connect(t, target):
        if t not in source:  # nothing makes it: its data is in the file
            source[t] = node("weight %d" % t)
        nodes[source[t]]["out"].append((names[t], target))
        nodes[target]["in"].append((names[t], source[t]))

    for t in g.get("inputs", []):
        source[t] = node("input %d" % t)
    for i, op in enumerate(g.get("operators", [])):
        code = codes[op.get("opcode_index", 0)]
        number = max(code.get("builtin_code", 0), code.get("deprecated_builtin_code", 0))
        name = node("%s #%d" % (code.get("custom_code") or OPS.get(number, number), i))
        operators.append((name, op))
        source.update({t: name for t in op.get("outputs", [])})
    for name, op in operators:
        for t in op.get("inputs", []):
            if t >= 0:  # -1 is an input left out
                connect(t, name)
    for t in g.get("outputs", []):
        connect(t, node("output %d" % t))
    return nodes


for name, n in graph("fixtures/tiny.tflite").items():
    print(name)
    for tensor, other in n["in"]:
        print("    in  %s from %s" % (tensor, other))
    for tensor, other in n["out"]:
        print("    out %s to %s" % (tensor, other))
```

```text
input 0
    out cond to IF #1
input 1
    out x to ADD #0
ADD #0
    in  x from input 1
    in  w from weight 2
    out y to IF #1
IF #1
    in  cond from input 0
    in  y from ADD #0
    out z to output 6
weight 2
    out w to ADD #0
output 6
    in  z from IF #1
```

The number after `#` is the position of the operator, the others are positions of tensors. In other models an operator can have an
output that nothing uses. An `IF` also leads to other subgraphs, by their position, in its options:
`subgraphs/0/operators/1/builtin_options` has `then_subgraph_index` and `else_subgraph_index`.

## Keras

The same path works for a `.keras` file, a `.weights.h5` file, the older `.h5`, and weights in several files.

### Shape

A variable is called by its layer and its number in it (`d1/0` is the kernel and `d1/1` the bias), or in the older `.h5` by the
name Keras stored.

```console
$ pparse get 'fixtures/seq.keras#ns+keras:/d1/0'
tensor @1:12076+128 = 40003([["name", "d1/0"], ["path", "layers/dense/vars/0"], ["layer", "d1"], ["role", "weight"], ["dtype", "F32"], ["itemsize", 4], ["shape", [8, 4]], ["nbytes", 128]])
$ pparse get 'fixtures/seq-legacy.h5#ns+keras:/seq/d1/kernel'
tensor @1:10408+128 = 40003([["name", "seq/d1/kernel"], ["path", "model_weights/d1/seq/d1/kernel"], ["layer", "d1"], ["role", "weight"], ["dtype", "F32"], ["itemsize", 4], ["shape", [8, 4]], ["nbytes", 128]])
```

The variables of the optimizer are in the file too; `role` tells them apart:

```python
for t in tensors("fixtures/seq.keras"):
    if t["role"] == "weight":
        print(t["name"], t["dtype"], t["shape"], "layer", t["layer"])
```

```text
d1/0 F32 [8, 4] layer d1
d1/1 F32 [4] layer d1
d2/0 F32 [4, 2] layer d2
d2/1 F32 [2] layer d2
```

### Weights

```python
print(array("fixtures/seq.keras#ns+keras:/d2/0"))
```

```text
[[-0.6151695   0.82429886]
 [ 0.33504868  0.08849669]
 [-0.997767    0.5666814 ]
 [ 0.1641655   0.25229192]]
```

For weights in several files, give the index and the name as it is in there, followed by the number:

```python
print(array("fixtures/shard.weights.json#ns+keras:/layers/dense_1/vars/0"))
```

```text
[[-0.45760274 -0.9619322 ]
 [-0.2438941  -0.8451116 ]
 [-0.7760713   0.5282409 ]
 [ 0.81201553 -0.88751054]]
```

### Graph

pparse has no nodes for the layers yet. They are in the configuration, which it reads as JSON: `config.json` in a `.keras`
file, `model_config` in the older `.h5`. Files with only weights have none.

A `Sequential` model is a chain, in the order of its layers:

```python
new = "fixtures/seq.keras#ns+keras:/config.json#ns+json:/config/layers"
old = "fixtures/seq-legacy.h5#ns+keras:/model_config#ns+json:/config/layers"
for path in new, old:
    print(" -> ".join("%s(%s)" % (l["class_name"], l["config"]["name"]) for l in tree(path)))
```

```text
InputLayer(input_layer) -> Dense(d1) -> Dense(d2)
InputLayer(input_layer) -> Dense(d1) -> Dense(d2)
```

In a functional model each layer says where its inputs come from, in `inbound_nodes`. This is the form of Keras 3; Keras 2
has lists of `[layer, call, output, arguments]` instead:

```python
def sources_of(x):
    """The layers whose output is somewhere in the arguments of a call."""
    if isinstance(x, dict):
        if x.get("class_name") == "__keras_tensor__":
            return [x["config"]["keras_history"][0]]
        x = list(x.values())
    return [s for v in x for s in sources_of(v)] if isinstance(x, list) else []


weights = {}
for t in tensors("fixtures/func.keras"):
    weights.setdefault(t.get("layer"), []).append(t["shape"])

for l in tree("fixtures/func.keras#ns+keras:/config.json#ns+json:/config/layers"):
    print(l["class_name"], l["name"], "from", sources_of(l["inbound_nodes"]), "weights", weights.get(l["name"], []))
```

```text
InputLayer img from [] weights []
Conv2D conv from ['img'] weights [[3, 3, 1, 2], [2]]
BatchNormalization bn from ['conv'] weights [[2], [2], [2], [2]]
InputLayer vec from [] weights []
Flatten flatten from ['bn'] weights []
Sequential inner from ['vec'] weights []
Concatenate cat from ['flatten', 'inner'] weights []
Dense out from ['cat'] weights [[35, 2], [2]]
```

`inner` is a model of its own: its layers are in `config/layers` of that entry, and its weights belong to those.

## HDF5

HDF5 is not a model format, but some models are plain HDF5 files. A dataset is a tensor, and its name is its path.

### Shape

```console
$ pparse get 'fixtures/seq-legacy.h5#ns+hdf5:/model_weights/d1/seq/d1/kernel'
tensor @1:10408+128 = 40003([["name", "model_weights/d1/seq/d1/kernel"], ["address", 9808], ["dtype", "F32"], ["itemsize", 4], ["shape", [8, 4]], ["nbytes", 128], ["layout", "contiguous"], ["data", 40002([1, 10408, 128])]])
```

### Weights

```python
print(array("fixtures/seq-legacy.h5#ns+hdf5:/model_weights/d2/seq/d2/kernel"))
```

```text
[[-0.6151695   0.82429886]
 [ 0.33504868  0.08849669]
 [-0.997767    0.5666814 ]
 [ 0.1641655   0.25229192]]
```

Datasets that are stored in chunks are put together and decompressed. External and virtual datasets, and the filters szip,
nbit and scale-offset, are not supported.

### Graph

There is none in the format. The groups and their attributes often show the layers:

```python
print(info("fixtures/seq-legacy.h5#ns+hdf5:/model_weights")["attributes"])
```

```text
{'layer_names': ['d1', 'd2'], 'backend': 'jax', 'keras_version': '3.16.0'}
```

## A model inside an archive

A path can go through gzip, tar and zip first. What follows is the same:

```console
$ pparse get 'fixtures/weights.tar.gz#dat+gzip:/#ns+tar:/model.safetensors#ns+safetensors:/a'
tensor @2:632+8 = 40003([["name", "a"], ["dtype", "F32"], ["shape", [2]], ["data_offsets", [0, 8]], ["nbytes", 8]])
```

```python
print(array("fixtures/weights.tar.gz#dat+gzip:/#ns+tar:/model.safetensors#ns+safetensors:/a"))
```

```text
[1. 2.]
```
