"""Parsers whose offsets are relative to their file give the same tree when the file sits inside another.

Found by the nested-fetch test: safetensors placed tensor nodes at file offsets in the parent's data, gguf
aligned its tensor data to the parent's offsets, and om sought absolute positions. Each file here is
parsed at the top level and as a slice 13 bytes into other data; the trees (tensor bytes included)
must match.
"""

from __future__ import annotations

import struct
from typing import Any, Callable

import pytest
from fixtures_numpy import npy_bytes
from fixtures_mlnet import linear_bytes as mlnet_linear
from fixtures_nnabla import nnb_bytes
from fixtures_batch import DATA
from pparse_fixtures import bytes_extraction, om_bytes, parse_with, safetensors_bytes, unwrap

import thirdparty.pparse.lib as pparse


def _gguf_bytes() -> bytes:
    """A minimal GGUF v3 file: one metadata string, two F32 tensors, 32-byte aligned data."""

    def string(s: str) -> bytes:
        raw = s.encode()
        return struct.pack("<Q", len(raw)) + raw

    tensors = {"a": [1.0, 2.0, 3.0], "b": [float(i) for i in range(10)]}
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1)
    out += string("general.name") + struct.pack("<I", 8) + string("tiny")  # type 8: string
    offset, blobs = 0, []
    for name, values in tensors.items():
        out += string(name) + struct.pack("<I", 1) + struct.pack("<Q", len(values)) + struct.pack("<IQ", 0, offset)
        blob = struct.pack(f"<{len(values)}f", *values)
        blob += bytes(-len(blob) % 32)
        blobs.append(blob)
        offset += len(blob)
    out += bytes(-len(out) % 32)
    return out + b"".join(blobs)


CASES = [
    pytest.param("thirdparty.pparse.lazy.torch7", "torch7", lambda: (DATA / "torch7" / "tiny.t7").read_bytes(), id="torch7"),
    pytest.param("thirdparty.pparse.lazy.torch7", "torch7", lambda: (DATA / "torch7" / "tiny_ascii.t7").read_bytes(), id="torch7-ascii"),
    pytest.param("thirdparty.pparse.lazy.ncnn", "ncnn", lambda: (DATA / "ncnn" / "tiny.param").read_bytes(), id="ncnn"),
    pytest.param("thirdparty.pparse.lazy.ncnn", "ncnn", lambda: (DATA / "ncnn" / "tiny.param.bin").read_bytes(), id="ncnn-binary"),
    pytest.param("thirdparty.pparse.lazy.mlnet", "mlnet", mlnet_linear, id="mlnet-model"),
    pytest.param("thirdparty.pparse.lazy.nnabla", "nnabla", nnb_bytes, id="nnabla-nnb"),
    pytest.param("thirdparty.pparse.lazy.numpy", "numpy", npy_bytes, id="numpy"),
    pytest.param("thirdparty.pparse.lazy.safetensors", "safetensors", lambda: safetensors_bytes({"x": (3, 4), "y": (5,)}), id="safetensors"),
    pytest.param("thirdparty.pparse.lazy.gguf", "gguf", _gguf_bytes, id="gguf"),
    pytest.param("thirdparty.pparse.lazy.om", "om", om_bytes, id="om"),
    pytest.param("thirdparty.pparse.lazy.mlir", "mlir", lambda: __import__("fixtures_mlir").mlir_fixture("resource.v6.mlirbc"), id="mlir"),
]


def _nested(raw: bytes, skip: int = 13) -> Any:
    outer = bytes_extraction(b"J" * skip + raw + b"T" * 40, "outer.bin")
    return pparse.BytesExtraction.child_of(
        outer, "inner", pparse.Range(outer.data().open(skip), len(raw)), provenance=pparse.Slice(outer, skip, len(raw))
    )


@pytest.mark.parametrize("module,key,make", CASES)
def test_nested_file_parses_like_a_top_level_one(module: str, key: str, make: Callable[[], bytes]) -> None:
    raw = make()
    top = unwrap(parse_with(module, bytes_extraction(raw, "f"), key))
    nested = unwrap(parse_with(module, _nested(raw), key))
    assert nested == top
