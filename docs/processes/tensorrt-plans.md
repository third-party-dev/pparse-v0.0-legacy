# What a TensorRT plan of revision 0 says of its weights

Found for yannt-1b9.5 on one plan of a YOLOv8n (187 layers, INT8, made for an Ampere GPU), by comparing it with another export of the same
weights. Results of reverse engineering of TensorRT are for personal research: do not publish or share them (NVIDIA's SLA; see
[tensorrt-tags.md](tensorrt-tags.md)). Names of records are ours. `u64`, `i64` ... are the scalars of the tagged stream.

## Tensors

| Record | Content |
|---|---|
| `806c` | An input or output of a layer: name, offsets, shape, scales. A negative number in a shape is a symbol. |
| `8011` | A list of integers: how many, and an array of them. |
| `804f` | `false`, or `true` with two of `8068`: the scales and the zero points. |
| `8068` | A type (0 is F32), a count, and `804e` with the offset in the blob. |

**The first list is where this part begins in the tensor.** A concatenation is done in place: each layer writes its part at its offset, and a
layer can read a part. In the plan 21 of the 24 tensors that are written at an offset are tiled exactly by their parts; the other three have
symbolic sizes on the axis.

## Types

`80c4` of a layer has one `80c5(80c6(...))` for each input, the kernel, and each output: offsets, shape, strides, largest shape, and a code of
the element type and arrangement. Codes seen: 0 F32, 2 I8 in blocks of 4 channels, 5 I8 in blocks of 32. `803c` (type, count, name) has other
codes: 0 F32, 2 I8. The codes 1, 3, 4 and 8 of the analytic were not seen here.

## The blob

The run of bytes before the layers. `8069` is a size in bytes and an offset in the blob.

- A constant has `803f(803c(type, count, name) ...)` and one `8069`.
- A convolution has `80c3` with five lists of `8069`: the kernel, the bias (F32), one F32 for each output of the kernel, one with ones, and one
  that was always empty. All but the kernel are padded to 32 numbers (16 for the blocks of 4).
- The third array has the scale of the kernel **times that of the input**. For each of the kernels compared, that divided by the scale of the
  input is the largest weight of the output over 127.
- The 56 biases that both exports have under the same name are equal bit for bit.

## How kernels are arranged

`K` outputs, `C` inputs, `R` rows, `S` columns; from the outermost index to the innermost.

| Layer | Arrangement | Checked on |
|---|---|---|
| I8 in and out, blocks of 32 | `[C / 32, R, S, K / 32, t(K % 32), C % 32]`, both padded with zeros to 32. `t(k)` has the bits of `k` in the order 2 1 4 3 0. | 54 kernels, 1x1 and 3x3 |
| I8 in, F32 out, blocks of 32 | `[C / 32, K, C % 32]`, `C` padded to 32 | 6 kernels, 1x1 only |
| I8, blocks of 4 | `[K, C / 4, R, S, C % 4]` | 2 kernels, 3x3 |
| The first layer (3 channels, a kernel of its own) | not solved: 48 bytes for each output, `[S, R, C]` with each padded to 4, and the outputs in an order of their own | 1 kernel |

The quantized weights were equal but for one in about 24,000, which differ by 1 (the rounding of the exporter).

These come from one plan and one GPU. Which arrangement a layer has depends on the code it was given, so the analytic does not undo it: it says
where the bytes are (`format.stored`) and gives no elements.

## Kernels

An array of bytes (`8002`) that is the code of a kernel is an ELF image, or a name in 1024 bytes and then a bundle of GPU code, or a name with 8 bytes
of zeros, which is a kernel of the library. The plan has 13, 21 and 1 of them. The parser gives them as `kernel` nodes and opens the code.
