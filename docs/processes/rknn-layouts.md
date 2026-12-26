# Rediscovering the layouts of RKNN weights

A compiled RKNN weight says which layout it is in (code 65 for the weights of a convolution), and sometimes its physical shape, but not
where each element is. yanntnxt reads such a weight only when the index
`packages/yanntnxt/python/thirdparty/yanntnxt/data/rknn-layouts.json` has the rule for all four of: the file's compiler version, its
target, the weight's dtype, and what reads the weight. Otherwise it says that the layout is not known, and records where the stored
bytes are, in the tensor's `format`. It never guesses. This is the procedure that fills the index and keeps it current (yannt-jtxy).

**A weight in layout 65 is never read as plain, even when its number of bytes is that of its shape.** With channel counts that fill
their blocks the sizes agree, and the order still differs.

## The rule

`analytics/npu_layout.py` describes a weight of logical shape `[K, C, *rest]` stored in blocks of its first two axes:
- **`k2`, `c2`:** the block sizes.
- **`order`:** the physical axes from the outermost in, from the tokens `K1`, `C1` (which block), `K2`, `C2` (where in the block) and
  `R0`, `R1`, … (the other axes).
- **`k_last`, `c_last`:** how large the last block of an axis is. A number is what its size is rounded up to a multiple of; a list has
  the sizes it can have. Without it the last block is as large as the others.
- **`flip`:** the kernel is stored backwards, as for a transposed convolution that is computed as a convolution.
- **`align`:** the number of elements of the whole weight is filled up to a multiple of this.

When `K1` and `C1` are the outermost axes, the analytic hands the hosts `parts` storage: one part per block, with strides inside it (with
`flip`, one per block and place in the kernel). Both hosts already read that, so a new rule needs no host change. A layout outside this
family shows up as "unsolved" in the report, and the family is then extended, with tests.

## What reads the weight

`rknn.reader_kind` names it from the node's op_type and the shapes in the file:

| Name | When |
|---|---|
| `conv` | `Conv`, or `Conv` with what the compiler joined to it (`ConvRelu`, `ConvAdd`, …) |
| `depthwise` | a kernel for each channel |
| `deconv`, `depthwise deconv` | the same for `ConvTranspose` |
| … `of an image` | the data is an input of the graph with 1, 3 or 4 channels |
| … `in groups` | neither all channels nor each by itself: not probed, so never in the index |

A product of matrices becomes a convolution with a kernel of 1, and is probed as one.

## What was found

rknn-toolkit2 2.3.2 and 2.5.0, on 2026-12-26: the same rules in both, for RK3562, RK3566, RK3568, RK3576 and RK3588, in F16 and INT8.
Each convolution rule holds for 259 shapes (251 for F16 on the RK3588 with 2.5.0, which splits some 7×7 kernels in two). The rules
themselves are in the index. All five store a convolution as `K1 C1 R0 R1 K2 C2`: blocks of outputs, blocks of inputs, the kernel, and
inside a block each output's inputs together.

**Checked against a real model.** The 75 convolution weights of a yolov5su compiled for the RK3588 in F16 (compiler 2.3.2) equal those of
the ONNX file it was made from.

**The quantization method does not matter.** INT8 probes quantized by channel are stored in the same sizes as those quantized by layer.

## The index

```json
{"platform": "rk3588", "dtype": "F16", "operator": "conv", "toolkit": {"from": "2.3.2", "to": "2.5.0"},
 "rule": {"k2": 16, "c2": 32, "order": ["K1", "C1", "R0", "R1", "K2", "C2"], "k_last": 1, "c_last": [8, 16, 32]}, "shapes": 251}
```

- The compiler version is the leading numbers of the root's `compiler` string; the platform is the root's `target`, in any case.
- `from` and `to` were tested. A version between them is taken to be the same, one outside them is not known.
- `shapes` is how many shapes of weights the rule was solved from. `report.py` puts no rule in the index from fewer than 10.

## Steps

1. **When.**
   - A new rknn-toolkit2 release on github.com/airockchip/rknn-toolkit2, or a new chip in its platform list.
   - Or the analytic reporting "it is stored in the layout of the NPU, …, which is not known" on a real file.
2. **Get the toolkit. This needs the user's OK each time.**
   - Download the x86-64 wheel for Python 3.11, and those of what it imports (it needs PyTorch to start: the CPU build is enough), each
     into a new empty folder. Unpack them into one folder with `pip install --no-deps --target`.
   - Converting needs no NPU. The toolkit needs a C library that is not much newer than itself: Debian 12 works.
   - The RKNN SDK License restricts redistribution: nothing of the toolkit, and none of the `.rknn` files it writes, goes into the
     repository. The rules are facts, written down here and in the index.
3. **Run the matrix.** `run.sh SITE SCRATCH [PLATFORM...]` does the whole chain, in a few minutes:
   - **`probes.py`** writes the probe ONNX models with our own writer (`tools/probes/onnx_writer.py`).
     - Each weight holds digits of its own flat index: base 2000 for F16, 250 for INT8. Zero never occurs, so a stored zero is padding.
     - The channel counts cross the block boundaries.
   - **`convert.py`** runs in a container with the toolkit and no network, and lists what the toolkit refused.
   - **`solve.py`** reads every converted file with ppnxt and yanntnxt, and rebuilds where each logical element is stored. It keeps the
     rules that, for all the shapes of a group, put **every** element where it was found and give the stored size.
     - INT8 weights do not say their scale in the file. It is worked out from what the probe holds; a wrong one is seen, since then not
       every element is found.
     - "Others" counts the rules that these shapes do not tell apart.
   - **`report.py`** compares the result with the index: `same`, `widen`, `changed`, `new`, `few` and `unsolved`. The exit code is 2 when
     something changed or was left unsolved.
4. **Review the report**, then run `report.py … --write`.
5. **Check.**
   - Run `test_chips.Rknn` and `test_rknn_layouts` in packages/yanntnxt/python/tests.
   - Where there is both an `.rknn` and its source, compare the decoded weights with those of the source.
6. **Record.** Add a note on the bd issue: toolkit version, platforms, what was solved and what was not.

## Tested without Rockchip files

`tests/test_rknn_layouts.py` checks the probes, the solver on bytes made from a rule, and `solve.py` and `report.py` on
`fixtures/rknn/npu-layout.rknn`, which `fixtures/generators/rknn_layout.py` writes by hand. `test_chips.Rknn` checks that the analytic
reads that fixture with the index, and says so when the index has no rule or one that gives another size.

## Open points (yannt-jtxy.1)

- **RV1103 and RV1106:** the graph in their files is not read, so neither are their weights. RV1126B and RK2118 were not probed.
- **MobileNet v2 with several input shapes** (RK3562, RK3576, INT8): its depthwise weights take twice the size of the rule, and on the
  RK3576 the first convolution's take more than that. They are reported as not known.
- **Weights read by other operators** (`exNorm`, `exSoftmax13`, `Concat`), **INT4 and 16-bit weights**, and **features** (layout 64) are not
  probed.
