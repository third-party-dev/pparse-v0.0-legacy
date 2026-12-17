"""Small ML.NET wire fixtures assembled without a .NET runtime."""

import io
import struct
import zipfile


def model_key(loader="TransformerChain", block=None, strings=(), version=0x10001, *, legacy=False):
    if block is None:
        block = struct.pack("<ii", 1, 7)
    data = bytearray(block)
    table = chars = table_size = chars_size = 0
    if strings:
        table = 256 + len(data)
        encoded = [value.encode("utf-16-le") for value in strings]
        limit = 0
        for value in encoded:
            limit += len(value)
            data.extend(struct.pack("<q", limit))
        table_size = len(encoded) * 8
        chars = table + table_size
        joined = b"".join(encoded)
        chars_size = len(joined)
        data.extend(joined)
    assembly = b"" if legacy else "Fixture.Assembly".encode("utf-16-le")
    assembly_offset = 0 if legacy else 256 + len(data)
    data.extend(assembly)
    tail = 256 + len(data)
    header = struct.pack(
        "<8sII6q8sII24s24sqqqI",
        b"ML\0MODEL",
        0x10001 if legacy else 0x10002,
        0x10001,
        256,
        len(block),
        table,
        table_size,
        chars,
        chars_size,
        b"TESTKEY!",
        version,
        version,
        loader.encode(),
        b"",
        tail,
        tail + 8,
        assembly_offset,
        len(assembly),
    )
    return header.ljust(256, b"\0") + data + b"LEDOM\0LM"


def idv_bytes():
    column = b"\x01x\x06Single\x00" + b"\x00\x01" + struct.pack("<qq", 256, 0)
    version = 0x0001000100010006
    header = struct.pack("<8sQQqqqi", b"CML\0DVB\0", version, version, 256, 256 + len(column), 0, 1)
    return header.ljust(256, b"\0") + column + b"\0BVD\0LMC"


def archive(*, windows=True, compression=zipfile.ZIP_STORED, extra=None):
    data = {
        "TrainingInfo/Version.txt": b"1.0.0.0\r\n",
        "TransformerChain/Transform_000/Model.key": model_key(
            "CopyTransform",
            struct.pack("<iii", 1, 0, 1),
            ("ŷ", "x"),
        ),
        "TransformerChain/Model.key": model_key(),
        "Schema": idv_bytes(),
    }
    data.update(extra or {})
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=compression) as z:
        for name, payload in data.items():
            z.writestr(name.replace("/", "\\") if windows else name, payload)
    return out.getvalue()


def linear_bytes(*, sparse=False):
    if sparse:
        block = struct.pack("<ifiiiii2f", 4, 0.25, 4, 2, 1, 3, 2, 2.5, -1.0)
    else:
        block = struct.pack("<ifiii2f", 4, 0.25, 2, 0, 2, 2.5, -1.0)
    return model_key("LinearRegressionExec", block, version=0x20001)
