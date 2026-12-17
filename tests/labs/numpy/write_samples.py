"""Generate NPY/NPZ samples and an independent NumPy/ZIP layout oracle."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np


def generate(directory):
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {
        "matrix": np.asfortranarray(np.arange(6, dtype=">f4").reshape(2, 3)),
        "scalar": np.array(7, dtype="<i8"),
        "records": np.zeros(2, dtype=np.dtype([("flag", "u1"), ("pair", ">i2", (2,))], align=True)),
        "unicode": np.zeros(2, dtype=[("λ", "<U2"), ("nested", [("count", "<u4")])]),
        "empty": np.empty((2, 0, 3), dtype="<i2"),
        "zero_width": np.empty(2, dtype="V0"),
        "objects": np.array([None, 42], dtype=object),
        "object_record": np.array([(42,)], dtype=[("label", object)]),
    }
    versions = {"records": (2, 0), "unicode": (3, 0)}
    oracle = {}
    for name, array in arrays.items():
        path = directory / f"{name}.npy"
        version = versions.get(name, (1, 0))
        with path.open("wb") as stream:
            np.lib.format.write_array(stream, array, version=version)
        with path.open("rb") as stream:
            detected = np.lib.format.read_magic(stream)
            width = 2 if detected == (1, 0) else 4
            length = int.from_bytes(stream.read(width), "little")
            header = stream.read(length)
            payload = stream.read()
        if not array.dtype.hasobject:
            with path.open("rb") as stream:
                decoded = np.load(stream, allow_pickle=False)
            assert decoded.dtype == array.dtype and np.array_equal(decoded, array)
            assert payload == array.tobytes(order="F" if array.flags.f_contiguous else "C")
        oracle[path.name] = {
            "version": detected, "header_length": length, "data_offset": 8 + width + length,
            "shape": array.shape, "descr": np.lib.format.dtype_to_descr(array.dtype),
            "itemsize": array.dtype.itemsize, "header": header.rstrip().decode("utf8"),
            "nbytes": len(payload), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
        }
    for name, writer, members in (
        ("stored", np.savez, {"layer/weight": arrays["matrix"], "bias": arrays["scalar"]}),
        ("deflated", np.savez_compressed, {"layer/weight": arrays["matrix"], "bias": arrays["scalar"]}),
        ("empty", np.savez, {}),
    ):
        path = directory / f"{name}.npz"
        writer(path, **members)
        with zipfile.ZipFile(path) as archive:
            oracle[path.name] = {
                entry.filename: [entry.header_offset, entry.compress_type, entry.file_size]
                for entry in archive.infolist()
            }
        with np.load(path, allow_pickle=False) as loaded:
            assert loaded.files == list(members)
            assert all(np.array_equal(loaded[key], array) for key, array in members.items())
    return oracle


if __name__ == "__main__":
    print(json.dumps(generate(Path(sys.argv[1])), ensure_ascii=False, indent=2))
