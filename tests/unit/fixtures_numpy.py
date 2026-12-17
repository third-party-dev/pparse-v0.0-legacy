"""Small, independent NumPy file fixtures."""

import io

import numpy as np


def npy_header(text, payload=b"", version=(1, 0)):
    width, encoding = (2, "latin1") if version == (1, 0) else (4, "utf-8" if version == (3, 0) else "latin1")
    header = text.encode(encoding)
    header += b" " * (-(8 + width + len(header) + 1) % 64) + b"\n"
    return b"\x93NUMPY" + bytes(version) + len(header).to_bytes(width, "little") + header + payload


def npy_bytes(array=None, version=(1, 0)):
    if array is None:
        array = np.asfortranarray(np.arange(6, dtype=">f4").reshape(2, 3))
    out = io.BytesIO()
    np.lib.format.write_array(out, array, version=version)
    return out.getvalue()


def npz_bytes(compressed=False, **arrays):
    out = io.BytesIO()
    writer = np.savez_compressed if compressed else np.savez
    writer(out, **arrays)
    return out.getvalue()
