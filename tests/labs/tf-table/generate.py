"""Produce small V1 and V2 checkpoints and trusted TensorFlow oracle data."""

import argparse
import json
from pathlib import Path

import tensorflow as tf


def tensor_json(value):
    if tf.is_tensor(value):
        value = value.numpy()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, bytes):
        return {"hex": value.hex()}
    if isinstance(value, list):
        return [tensor_json(item) for item in value]
    return value


def oracle(prefix):
    reader = tf.train.load_checkpoint(str(prefix))
    shapes = reader.get_variable_to_shape_map()
    dtypes = reader.get_variable_to_dtype_map()
    return {
        name: {
            "shape": shapes[name],
            "dtype": dtypes[name].name,
            "value": tensor_json(reader.get_tensor(name)),
        }
        for name in sorted(shapes)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    output = args.directory.resolve()
    output.mkdir()
    names = ["scope/count", "scope/weights", "scope/words"]
    values = [
        tf.constant(7, tf.int64),
        tf.constant([[1.25, 2.5], [3.75, -4]], tf.float32),
        tf.constant([b"a", b"", b"bc"]),
    ]
    for basename, save in (
        ("v1.ckpt", lambda p: tf.raw_ops.Save(filename=p, tensor_names=names, data=values)),
        (
            "v2.ckpt",
            lambda p: tf.raw_ops.SaveV2(
                prefix=p,
                tensor_names=names,
                shape_and_slices=[""] * len(names),
                tensors=values,
            ),
        ),
    ):
        prefix = str(output / basename)
        save(prefix)
        (output / (basename + ".oracle.json")).write_text(json.dumps(oracle(prefix), indent=2) + "\n")
    parts = [tf.constant([[0, 1], [2, 3]]), tf.constant([[4, 5], [6, 7]])]
    names = ["split", "split"]
    slices = ["4 2 0,2:-", "4 2 2,2:-"]
    v1 = str(output / "v1-sliced.ckpt")
    tf.raw_ops.SaveSlices(filename=v1, tensor_names=names, shapes_and_slices=slices, data=parts)
    v2 = str(output / "v2-sliced.ckpt")
    tf.raw_ops.SaveV2(prefix=v2, tensor_names=names, shape_and_slices=slices, tensors=parts)
    for prefix, restored in (
        (v1, tf.raw_ops.RestoreSlice(file_pattern=v1, tensor_name="split", shape_and_slice="", dt=tf.int32)),
        (v2, tf.raw_ops.RestoreV2(prefix=v2, tensor_names=["split"], shape_and_slices=[""], dtypes=[tf.int32])[0]),
    ):
        result = {
            "split": {"shape": list(restored.shape), "dtype": restored.dtype.name, "value": tensor_json(restored)}
        }
        Path(prefix + ".oracle.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Generated V1 and V2 checkpoints with TensorFlow {tf.__version__}")


if __name__ == "__main__":
    main()
