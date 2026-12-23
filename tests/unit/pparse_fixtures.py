"""Fixture builders and helpers for pparse unit tests.

Fixtures are generated in-test with the standard library so the suite needs
neither torch nor the (git-ignored) model files under tests/data/models.
"""

from __future__ import annotations

import collections
import contextlib
import io
import json
import math
import pickle
import struct
import sys
import types
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple


from fixtures_7z import sevenzip_bytes  # noqa: E402,F401  (7z writer, PLAN-7z §10)

TESTS_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = TESTS_DIR / "data"
YOLO_DIR = DATA_DIR / "models" / "yolo"


# ----- helpers -----


def bytes_extraction(data: bytes, name: str = "data.bin") -> Any:
    """Return a root BytesExtraction over in-memory ``data``."""
    import thirdparty.pparse.lib as pparse

    source = pparse.BytesIoData(io.BytesIO(data))
    return pparse.BytesExtraction(name=name, reader=pparse.Range(source.open(), source.length))


def file_extraction(path: Path) -> Any:
    """Return a root BytesExtraction over the file at ``path``."""
    import thirdparty.pparse.lib as pparse

    source = pparse.FileData(path=str(path))
    return pparse.BytesExtraction(name=str(path), reader=pparse.Range(source.open(), source.length))


def parse_with(module_name: str, extraction: Any, parser_id: str, **options: Any) -> Any:
    """Configure parser ``module_name`` on ``extraction``, load its root and return it."""
    import thirdparty.pparse.lib as pparse

    factory = pparse.default_registry().parser(module_name)
    parser = factory(**options)(extraction, parser_id)
    root = parser.new_result_root()
    root.load()
    return root


@contextlib.contextmanager
def quiet() -> Iterator[None]:
    """Silence views that print parse errors to stdout."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


# ----- format builders -----


class _Unseekable(io.RawIOBase):
    """Write-only stream that cannot seek, so zipfile emits data descriptors (as torch does)."""

    def __init__(self) -> None:
        self.buf = io.BytesIO()

    def writable(self) -> bool:
        return True

    def write(self, data: Any) -> int:
        return self.buf.write(data)


def zip_bytes(
    entries: Dict[str, bytes], compression: int = zipfile.ZIP_DEFLATED, data_descriptors: bool = True
) -> bytes:
    """Build a zip archive.

    Args:
        entries: ``{name: bytes}``.
        compression: ``zipfile.ZIP_STORED`` or ``zipfile.ZIP_DEFLATED``.
        data_descriptors: Write through an unseekable stream so every entry has a
            data descriptor (flag 0x08), like torch.save() archives.
    """
    stream: Any = _Unseekable() if data_descriptors else io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=compression) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return stream.buf.getvalue() if data_descriptors else stream.getvalue()


def zip64_end_records(blob: bytes) -> bytes:
    """Rewrite a zip so every member uses zip64 extra fields and the archive has zip64 end records
    (what torch.save writes, here with 0xFFFFFFFF placeholders in the classic records)."""
    eocd = blob.rfind(b"PK\x05\x06")
    count, cd_size, cd_offset = struct.unpack_from("<HII", blob, eocd + 10)
    cd, pos = bytearray(), cd_offset
    for _ in range(count):
        csize, usize, nlen, xlen, clen = struct.unpack_from("<IIHHH", blob, pos + 20)
        offset = struct.unpack_from("<I", blob, pos + 42)[0]
        fixed = bytearray(blob[pos : pos + 46])
        struct.pack_into("<II", fixed, 20, 0xFFFFFFFF, 0xFFFFFFFF)
        struct.pack_into("<H", fixed, 30, xlen + 28)
        struct.pack_into("<I", fixed, 42, 0xFFFFFFFF)
        name_extra = blob[pos + 46 : pos + 46 + nlen + xlen]
        z64 = struct.pack("<HHQQQ", 1, 24, usize, csize, offset)
        cd += fixed + name_extra + z64 + blob[pos + 46 + nlen + xlen : pos + 46 + nlen + xlen + clen]
        pos += 46 + nlen + xlen + clen
    z64_pos = cd_offset + len(cd)
    end = struct.pack("<4sQHHIIQQQQ", b"PK\x06\x06", 44, 45, 45, 0, 0, count, count, len(cd), cd_offset)
    locator = struct.pack("<4sIQI", b"PK\x06\x07", 0, z64_pos, 1)
    classic = struct.pack("<4sHHHHIIH", b"PK\x05\x06", 0, 0, 0xFFFF, 0xFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0)
    return blob[:cd_offset] + bytes(cd) + end + locator + classic


@contextlib.contextmanager
def _fake_torch() -> Iterator[Tuple[Any, Any]]:
    """Install stand-in ``torch`` modules so pickle can name torch globals."""
    torch = types.ModuleType("torch")
    utils = types.ModuleType("torch._utils")

    class FloatStorage:
        pass

    FloatStorage.__module__ = "torch"
    FloatStorage.__qualname__ = FloatStorage.__name__ = "FloatStorage"

    def _rebuild_tensor_v2(*args: Any) -> None:
        pass

    _rebuild_tensor_v2.__module__ = "torch._utils"
    _rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"

    torch.FloatStorage = FloatStorage  # type: ignore[attr-defined]
    torch._utils = utils  # type: ignore[attr-defined]
    utils._rebuild_tensor_v2 = _rebuild_tensor_v2  # type: ignore[attr-defined]
    saved = {k: sys.modules.get(k) for k in ("torch", "torch._utils")}
    sys.modules["torch"] = torch
    sys.modules["torch._utils"] = utils
    try:
        yield FloatStorage, _rebuild_tensor_v2
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def torch_state_dict_pickle(tensors: Dict[str, Tuple[str, Tuple[int, ...]]]) -> bytes:
    """Pickle a torch-style state dict ``{name: (storage_key, shape)}`` the way torch.save does."""
    with _fake_torch() as (FloatStorage, rebuild):

        class Storage:
            def __init__(self, key: str, count: int) -> None:
                self.key, self.count = key, count

        class Tensor:
            def __init__(self, storage: Storage, shape: Tuple[int, ...]) -> None:
                self.storage, self.shape = storage, shape

            def __reduce__(self) -> Any:
                stride = tuple(math.prod(self.shape[i + 1 :]) for i in range(len(self.shape)))  # row-major
                return (rebuild, (self.storage, 0, self.shape, stride, False, collections.OrderedDict()))

        class Pickler(pickle.Pickler):
            def persistent_id(self, obj: Any) -> Any:
                if isinstance(obj, Storage):
                    return ("storage", FloatStorage, obj.key, "cpu", obj.count)
                return None

        state = collections.OrderedDict()
        for name, (key, shape) in tensors.items():
            count = 1
            for dim in shape:
                count *= dim
            state[name] = Tensor(Storage(key, count), shape)

        buf = io.BytesIO()
        Pickler(buf, protocol=2).dump(state)
        return buf.getvalue()


def pytorch_zip_bytes() -> bytes:
    """A minimal torch.save()-style zip: data.pkl plus raw float32 storages."""
    pkl = torch_state_dict_pickle({"layer.weight": ("0", (2, 2)), "layer.bias": ("1", (2,))})
    return zip_bytes(
        {
            "archive/data.pkl": pkl,
            "archive/data/0": struct.pack("<4f", 1, 2, 3, 4),
            "archive/data/1": struct.pack("<2f", 5, 6),
            "archive/version": b"3\n",
        },
        compression=zipfile.ZIP_STORED,
    )


def safetensors_bytes(tensors: Dict[str, Tuple[int, ...]], metadata: Optional[Dict[str, str]] = None) -> bytes:
    """Build a float32 safetensors file with sequential values."""
    header: Dict[str, Any] = {}
    blobs = []
    offset = 0
    for name, shape in tensors.items():
        count = 1
        for dim in shape:
            count *= dim
        blob = struct.pack(f"<{count}f", *range(count))
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [offset, offset + len(blob)]}
        offset += len(blob)
        blobs.append(blob)
    if metadata is not None:
        header["__metadata__"] = metadata
    hjson = json.dumps(header).encode()
    return struct.pack("<Q", len(hjson)) + hjson + b"".join(blobs)


def om_bytes() -> bytes:
    """A minimal OM file: header, a u64 partition table, one ModelDef partition holding ``{name: 'm', version: 5}``."""
    pb = b"\x0a\x01m" + b"\x10\x05"
    header = bytearray(0x100)
    header[0:12] = b"IMOD" + struct.pack("<II", 0x100, 0x20000000)  # magic, headsize, version
    header[0x54] = ord("m")  # name
    return bytes(header) + struct.pack("<Q", 1) + struct.pack("<QQQ", 0, 0, len(pb)) + pb


FLATBUFFERS_SCHEMA: Dict[str, Any] = {
    "root_table": {"name": "T"},
    "objects": [
        {
            "name": "T",
            "fields": [
                {"name": "x", "id": 0, "type": {"base_type": "Int"}},
                {"name": "s", "id": 1, "type": {"base_type": "String"}},
            ],
        }
    ],
    "enums": [],
}


def flatbuffers_bytes() -> bytes:
    """A flatbuffer with root table ``T {x: 42, s: "hi"}`` (matches FLATBUFFERS_SCHEMA)."""
    return (
        struct.pack("<I", 12)  # root table offset
        + struct.pack("<HHHH", 8, 12, 4, 8)  # vtable: size, table size, field offsets
        + struct.pack("<i", 8)  # table: soffset to vtable
        + struct.pack("<i", 42)  # x
        + struct.pack("<I", 4)  # s: offset to string
        + struct.pack("<I", 2)
        + b"hi\x00\x00"
    )


XML_DOC = b'<?xml version="1.0"?>\n<root a="1"><child>text</child></root>\n'


_FINISH = object()  # work-list marker: turn a filled list into a tuple and store it


def unwrap(value: Any) -> Any:
    """Replace ``Node``s by their (loaded) values, all the way down, for comparisons.

    Uses a work list, so a deeply nested tree costs no call depth here. (Comparing two
    very deep results with ``==`` still recurses inside Python; use
    ``load_harness.snapshot_digest`` for those.)
    """
    import thirdparty.pparse.lib as pparse

    out: List[Any] = [None]
    work: List[Any] = [(value, out, 0)]
    while work:
        v, target, key = work.pop()
        if v is _FINISH:
            items, parent = target
            parent[key] = tuple(items)
            continue
        while isinstance(v, pparse.Node):
            v = v.value
        if isinstance(v, dict):
            new_dict: Dict[Any, Any] = dict.fromkeys(v)  # keeps the key order
            target[key] = new_dict
            work.extend((item, new_dict, k) for k, item in v.items())
        elif isinstance(v, list):
            new_list: List[Any] = [None] * len(v)
            target[key] = new_list
            work.extend((item, new_list, i) for i, item in enumerate(v))
        elif isinstance(v, tuple):
            items = [None] * len(v)
            work.append((_FINISH, (items, target), key))
            work.extend((item, items, i) for i, item in enumerate(v))
        else:
            target[key] = v
    return out[0]


def deep(value: Any) -> Any:
    """Structural snapshot for equivalence checks (Plan 2 §12 invariant 2).

    Nodes compare by class and (loaded) value, buffers by content, tuples by
    value; mutable containers are visited once (shared/cyclic ones become a marker).
    Values are visited depth first, in order, from a work list (no recursion).
    """
    import thirdparty.pparse.lib as pparse

    memo: Dict[int, Any] = {}
    out: List[Any] = [None]
    work: List[Any] = [(value, out, 0)]
    while work:
        v, target, key = work.pop()
        if v is _FINISH:
            items, parent = target
            parent[key] = tuple(items)
        elif isinstance(v, pparse.Node):
            triple: List[Any] = ["node", type(v).__name__, None]
            work.append((_FINISH, (triple, target), key))
            work.append((v.value, triple, 2))
        elif isinstance(v, io.BytesIO):
            target[key] = ("buffer", v.getvalue())
        elif isinstance(v, tuple):
            items = [None] * len(v)
            target[key] = ("tuple", type(v).__name__, items)
            work.extend((item, items, i) for i, item in reversed(list(enumerate(v))))
        elif isinstance(v, (list, dict, set)):
            if id(v) in memo:
                target[key] = ("seen",)
                continue
            memo[id(v)] = True
            if isinstance(v, dict):
                pairs: List[Any] = [None] * len(v)
                target[key] = ("dict", pairs)
                for i, (k, item) in reversed(list(enumerate(v.items()))):
                    pair: List[Any] = [None, None]
                    work.append((_FINISH, (pair, pairs), i))
                    work.append((item, pair, 1))
                    work.append((k, pair, 0))
            elif isinstance(v, set):
                target[key] = ("set", sorted(repr(item) for item in v))
            else:
                items = [None] * len(v)
                target[key] = ("list", items)
                work.extend((item, items, i) for i, item in reversed(list(enumerate(v))))
        elif isinstance(v, bytes):
            target[key] = (type(v).__name__, bytes(v))
        else:
            target[key] = v
    return out[0]


def roundtrip(extraction: Any, **options: Any) -> Tuple[str, Any, str]:
    """save -> load -> save; returns ``(first_xml, imported_root_extraction, second_xml)``."""
    import thirdparty.pparse.lib as pparse

    first = pparse.save_xml_string(extraction, **options)
    imported = pparse.load_xml(first.encode())
    second = pparse.save_xml_string(imported, **options)
    return first, imported, second


def make_repo(root: Path) -> Path:
    """A synthetic repository for scanner tests (see test_scan.py)."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "src").mkdir()
    (root / "models").mkdir()
    (root / ".git" / "objects").mkdir(parents=True)
    (root / "README.md").write_text("# repo\n")
    (root / "src" / "train.py").write_text("import torch\n")
    (root / "src" / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(64))
    (root / ".git" / "objects" / "ab").write_bytes(b"x" * 10)
    (root / "broken.json").write_bytes(b'{"a": [1, 2')
    models = root / "models"
    (models / "config.json").write_text(json.dumps({"model_type": "toy"}))
    (models / "model-00001.safetensors").write_bytes(safetensors_bytes({"a": (2,), "b": (3,)}))
    (models / "model-00002.safetensors").write_bytes(safetensors_bytes({"c": (2, 2)}))
    weight_map = {"a": "model-00001.safetensors", "b": "model-00001.safetensors", "c": "model-00002.safetensors"}
    (models / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    (models / "net.xml").write_text('<?xml version="1.0"?>\n<net name="toy"><layers/></net>\n')
    (models / "net.bin").write_bytes(bytes(range(256)) * 4)
    (models / "weights.pt").write_bytes(pytorch_zip_bytes())
    inner = zip_bytes({"deep/data.json": b'{"deep": [1, 2, 3]}', "deep/note.txt": b"hi"}, data_descriptors=False)
    members = {
        "bundle/inner.zip": inner,
        "bundle/model.pt": pytorch_zip_bytes(),
        "bundle/doc.xml": XML_DOC,
        "bundle/p.pkl": pickle.dumps({"k": [1, 2]}, protocol=2),
    }
    (root / "bundle.zip").write_bytes(zip_bytes(members, zipfile.ZIP_STORED, data_descriptors=True))
    return root
