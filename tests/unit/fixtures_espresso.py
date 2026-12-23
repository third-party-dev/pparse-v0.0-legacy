"""A synthetic Espresso triple following the layout in FORMAT-espresso.md."""

import json
import struct

NET = dict(
    storage="model.espresso.weights",
    properties={},
    format_version=200,
    layers=[
        dict(type="convolution", name="conv", bottom="image", top="conv", C=2, K=3, Nx=1, Ny=1, n_groups=1,
             blob_weights=3, blob_biases=1, has_biases=1, weights={}),
        dict(type="softmax", name="prob", bottom="conv", top="out", C=2, weights={}),
    ],
)
BLOBS = [bytes(8), struct.pack("<8f", 1, 2, 0, 0, 0, 0, 0, 0), b"", struct.pack("<6f", *range(6))]


def net() -> bytes:
    return json.dumps(NET, indent=1).encode()


def shape() -> bytes:
    return json.dumps(dict(layer_shapes=dict(conv=dict(n=1, k=2, w=4, h=4)))).encode()


def weights(blobs=BLOBS) -> bytes:
    table = b"".join(struct.pack("<QQ", key, len(blob)) for key, blob in enumerate(blobs))
    return struct.pack("<Q", len(blobs)) + table + b"".join(blobs)
