"""Plan 1 §5: every extraction is linked into the tree and records its provenance."""

from __future__ import annotations

import io
import zipfile
import zlib
from pathlib import Path
from typing import Any, List

import pytest

import thirdparty.pparse.lib as pparse

from pparse_fixtures import bytes_extraction, file_extraction, om_bytes, parse_with, quiet, safetensors_bytes, zip_bytes


def walk(extraction: Any) -> List[Any]:
    out = [extraction]
    for child in extraction.children():
        out.extend(walk(child))
    return out


def window(extraction: Any, offset: int, length: int) -> bytes:
    return extraction.data().open(offset).peek(length)


def rebuild(provenance: Any) -> bytes:
    """Recompute an extraction's bytes from its Slice/Derived provenance alone."""
    parent = provenance.parent()
    raw = window(parent, provenance.offset, provenance.length)
    if isinstance(provenance, pparse.Slice) or provenance.recipe == pparse.provenance.RECIPE_ZIP_STORED:
        return raw
    if provenance.recipe == pparse.provenance.RECIPE_ZIP_INFLATE:
        return zlib.decompressobj(-zlib.MAX_WBITS).decompress(raw)
    raise AssertionError(provenance)


def all_bytes(extraction: Any) -> bytes:
    reader = extraction.open()
    return reader.peek(reader.left())


def test_pytorch_extraction_tree(pt_path: Path) -> None:
    from thirdparty.pparse.view.pytorch import PyTorch

    with quiet():
        pt = PyTorch().open_fpath(str(pt_path))
    root = pt._extraction
    names = [e.name() for e in walk(root)]
    zip_ex = root.children()[0]
    entries = [e.value["fname"] for e in pt.root_node()._value["zip"].value]
    # Every zip entry is a child extraction of the archive (format version 2, D6).
    assert names == [str(pt_path), "data.zip"] + entries and "archive/data.pkl" in entries

    pkl_ex = next(c for c in zip_ex.children() if c.name() == "archive/data.pkl")
    assert isinstance(root.provenance(), pparse.Root) and isinstance(root.provenance().data, pparse.FileData)
    assert isinstance(zip_ex.provenance(), pparse.Slice) and zip_ex.provenance().parent() is root
    assert zip_ex.data() is root.data()

    prov = pkl_ex.provenance()  # a stored entry: a slice of the archive, no copy
    assert isinstance(prov, pparse.Slice) and prov.parent() is zip_ex and pkl_ex.data() is zip_ex.data()
    assert all_bytes(pkl_ex)[:2] == b"\x80\x02" or all_bytes(pkl_ex)[:1] == b"\x80"

    # Nested roots are reachable both from the parent's value and from the child's results.
    pt_root = pt.root_node()
    assert zip_ex.results() == {"zip": pt_root._value["zip"]}
    assert pkl_ex.results() == {"pkl": pt_root._value["pkl"]}


@pytest.mark.parametrize(
    "compression,recipe", [(zipfile.ZIP_STORED, "zip-stored"), (zipfile.ZIP_DEFLATED, "zip-inflate")]
)
def test_zip_entry_provenance_rebuilds_bytes(compression: int, recipe: str) -> None:
    payload = b"pparse " * 200
    # Supported combos: stored+descriptors (torch layout) and deflated without descriptors.
    data = zip_bytes({"a/b.bin": payload}, compression, data_descriptors=(compression == zipfile.ZIP_STORED))
    extraction = bytes_extraction(data, "x.zip")
    root = parse_with("thirdparty.pparse.lazy.zip", extraction, "zip")
    entry = root._value[0]

    prov = root.ctx().parser().entry_provenance(entry)
    assert prov.recipe == recipe and prov.parent() is extraction
    assert rebuild(prov) == payload == entry._value["decomp_data"].value.getvalue()
    assert prov.crc32 == zlib.crc32(payload)


def test_safetensors_header_is_a_slice(tmp_path: Path) -> None:
    path = tmp_path / "m.safetensors"
    path.write_bytes(safetensors_bytes({"t": (2, 3)}))
    extraction = file_extraction(path)
    root = parse_with("thirdparty.pparse.lazy.safetensors", extraction, "safetensors")

    (header_ex,) = extraction.children()
    assert header_ex.name() == "header.json"
    prov = header_ex.provenance()
    assert isinstance(prov, pparse.Slice) and prov.offset == 8
    assert header_ex.results()["json"] is root._value["header"]
    assert sorted(root._value["tensors"]) == ["t"]


def test_safetensors_index_shards_are_files(safetensors_index_dir: Path) -> None:
    index_path = safetensors_index_dir / "model.safetensors.index.json"
    extraction = file_extraction(index_path)
    root = parse_with("thirdparty.pparse.lazy.safetensors.index", extraction, "safetensors_index")

    children = extraction.children()
    names = [Path(c.name()).name for c in children]
    # index.json slice + each shard exactly once (even though weight_map names shard 1 twice).
    assert names == ["index.json", "model-00001.safetensors", "model-00002.safetensors"]
    for shard in children[1:]:
        prov = shard.provenance()
        assert isinstance(prov, pparse.File) and prov.parent() is extraction
        assert Path(prov.path).parent == safetensors_index_dir
        assert isinstance(shard.data(), pparse.FileData)
        # Each shard's own JSON header is its child.
        assert [c.name() for c in shard.children()] == ["header.json"]
    assert sorted(root._value["tensors"]) == ["a", "b", "c"]


def test_om_nested_protobuf_is_a_slice() -> None:
    from thirdparty.pparse.view.om import Om

    with quiet():
        om = Om().from_bytesio(io.BytesIO(om_bytes()))
    (pb_ex,) = om._extraction.children()
    prov = pb_ex.provenance()
    assert isinstance(prov, pparse.Slice)
    assert (prov.offset, prov.length) == (0x100 + 32 + 0x80, 5)
    assert all_bytes(pb_ex) == b"\x0a\x01m\x10\x05"


def test_root_and_child_helpers() -> None:
    parent = bytes_extraction(b"0123456789", "p")
    reader = parent.open()
    reader.seek(4)
    child = pparse.BytesExtraction.child_of(parent, "c", reader)
    assert child.source() is parent and child.root() is parent
    assert (child.provenance().offset, child.provenance().length) == (4, 6)

    # A reader over different data needs explicit provenance.
    other = bytes_extraction(b"zz", "o").open()
    with pytest.raises(ValueError, match="explicit provenance"):
        pparse.BytesExtraction.child_of(parent, "bad", other)

    # An extraction belongs to one parent only.
    with pytest.raises(ValueError):
        bytes_extraction(b"q").add_child(child)

    assert pparse.BytesExtraction.for_reader("r", other).source() is None


def test_derived_rejects_unknown_recipe() -> None:
    with pytest.raises(ValueError):
        pparse.Derived(bytes_extraction(b""), "gunzip", 0, 0)


# ----- Formerly known zip parser bugs (fixed with zip64 support). -----


def test_zip_stored_without_descriptor() -> None:
    data = zip_bytes({"a": b"x" * 10}, zipfile.ZIP_STORED, data_descriptors=False)
    root = parse_with("thirdparty.pparse.lazy.zip", bytes_extraction(data), "zip")
    assert root._value[0]._value["decomp_data"].value.getvalue() == b"x" * 10


def test_zip_deflated_with_descriptors() -> None:
    data = zip_bytes({"a": b"x" * 10, "b": b"y" * 10}, zipfile.ZIP_DEFLATED, data_descriptors=True)
    root = parse_with("thirdparty.pparse.lazy.zip", bytes_extraction(data), "zip")
    assert len(root._value) == 2
