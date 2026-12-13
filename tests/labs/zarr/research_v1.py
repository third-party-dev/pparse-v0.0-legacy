"""Write a tiny historical Zarr v1 store and verify its values independently."""

import argparse
import collections
import collections.abc
import hashlib
import importlib
import json
import struct
import zlib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    # Zarr 1.1.0 imports MutableMapping from its pre-Python 3.10 location.
    collections.MutableMapping = collections.abc.MutableMapping
    zarr = importlib.import_module("zarr")
    np = importlib.import_module("numpy")
    assert zarr.__version__ == "1.1.0"

    args.output.mkdir()
    store = zarr.DirectoryStore(str(args.output))
    zarr.init_store(
        store, shape=(2, 3), chunks=(2, 2), dtype="<i2", fill_value=-7, compression="zlib", compression_opts=1
    )
    array = zarr.Array(store)
    array[:, :2] = np.array([[1, 2], [3, 4]], dtype="<i2")
    array.attrs["purpose"] = "research"
    restored = zarr.Array(store)[:].tolist()
    assert restored == [[1, 2, -7], [3, 4, -7]]

    raw = {path.name: path.read_bytes() for path in args.output.iterdir()}
    assert set(raw) == {"meta", "attrs", "0.0"}
    assert json.loads(raw["meta"]) == {
        "zarr_format": 1,
        "shape": [2, 3],
        "chunks": [2, 2],
        "dtype": "<i2",
        "fill_value": -7,
        "compression": "zlib",
        "compression_opts": 1,
        "order": "C",
    }
    assert json.loads(raw["attrs"]) == {"purpose": "research"}
    decoder = zlib.decompressobj()
    chunk = raw["0.0"]
    decoded = decoder.decompress(chunk)
    assert decoder.eof and not decoder.unused_data
    assert decoded == struct.pack("<4h", 1, 2, 3, 4)
    assert chunk[:2] == b"\x78\x01"
    assert zlib.decompress(chunk[2:-4], wbits=-zlib.MAX_WBITS) == decoded
    assert int.from_bytes(chunk[-4:], "big") == zlib.adler32(decoded)

    observations = {
        "versions": {"zarr": zarr.__version__, "numpy": np.__version__, "zlib": zlib.ZLIB_RUNTIME_VERSION},
        "restored": restored,
        "decoded_chunk_hex": decoded.hex(),
        "values": {
            key: {
                "size": len(value),
                "sha256": hashlib.sha256(value).hexdigest(),
                **({"hex": value.hex()} if key == "0.0" else {"json": json.loads(value)}),
            }
            for key, value in raw.items()
        },
    }
    print(json.dumps(observations, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
