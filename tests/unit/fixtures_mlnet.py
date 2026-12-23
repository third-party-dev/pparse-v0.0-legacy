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


# ----- IDV writer (BinarySaver / Codecs.cs layouts), yannt-b2m -----


def leb(value):
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def net_string(text):
    raw = text.encode("utf-8")
    return leb(len(raw)) + raw


def codec(name, params=b""):
    return net_string(name) + leb(len(params)) + params


def vbuffer_codec(item, dims):
    return codec("VBuffer", item + struct.pack(f"<i{len(dims)}i", len(dims), *dims))


def key2_codec(item, count):
    return codec("Key2", item + struct.pack("<Q", count))


def text_block(values):
    """TextCodec: count, UTF-16 end boundaries (high bit: missing), one string."""
    joined, bounds = "", []
    for value in values:
        joined += value or ""
        units = len(joined.encode("utf-16-le")) // 2
        bounds.append(units | (1 << 31) if value is None else units)
    return struct.pack(f"<i{len(values)}I", len(values), *bounds) + net_string(joined)


def bool_block(values):
    out = bytearray((len(values) + 7) // 8)
    for k, value in enumerate(values):
        if value:
            out[k >> 3] |= 1 << (k & 7)
    return bytes(out)


def dvbool_block(values):
    words = [0] * ((len(values) + 15) // 16)
    for k, value in enumerate(values):
        words[k >> 4] |= {False: 0, True: 1, None: 2}[value] << (2 * (k & 15))
    return struct.pack(f"<{len(words)}I", *words)


def vbuffer_block(vectors, fixed, inner):
    """VBufferCodec: ``vectors`` are lists (dense) or ``(length, indices, values)`` (sparse); ``inner`` packs values."""
    lengths = [len(v) if isinstance(v, list) else v[0] for v in vectors]
    counts = [-1 if isinstance(v, list) else len(v[1]) for v in vectors]
    indices = [i for v in vectors if not isinstance(v, list) for i in v[1]]
    values = [x for v in vectors for x in (v if isinstance(v, list) else v[2])]
    size = fixed if fixed else (lengths[0] if len(set(lengths)) == 1 else 0)
    out = struct.pack("<ii", len(vectors), size)
    if not size:
        out += struct.pack(f"<{len(lengths)}i", *lengths)
    out += struct.pack(f"<{len(counts)}i", *counts) + struct.pack(f"<i{len(indices)}i", len(indices), *indices)
    return out + inner(values)


def compress(raw, kind):
    import zlib

    if kind == 0:
        return raw
    if kind == 1:
        packer = zlib.compressobj(9, zlib.DEFLATED, -15)
        return packer.compress(raw) + packer.flush()
    return zlib.compress(raw)


def idv_file(columns, rows, version=0x0001000100010006):
    """``columns``: dicts with ``name``, ``codec`` (descriptor bytes), ``blocks`` (uncompressed payloads, one per
    ``rows_per_block`` rows), ``rows_per_block``, ``compression`` and optional ``metadata``: ``(kind, codec, payload,
    compression)``. Layout as BinarySaver writes it: blocks, lookup tables, metadata, then the column TOC and tail."""
    body = bytearray(256)
    entries = []
    for column in columns:
        lookup = []
        for raw in column["blocks"]:
            packed = compress(raw, column["compression"])
            lookup.append(struct.pack("<qii", len(body), len(packed), len(raw)))
            body += packed
        lookup_offset = len(body)
        body += b"".join(lookup)
        metadata_offset = 0
        if column.get("metadata"):
            placed = []
            for kind, meta_codec, payload, meta_compression in column["metadata"]:
                packed = compress(payload, meta_compression)
                placed.append((kind, meta_codec, meta_compression, len(body), len(packed)))
                body += packed
            metadata_offset = len(body)
            body += leb(len(placed))
            for kind, meta_codec, meta_compression, offset, length in placed:
                body += net_string(kind) + meta_codec + bytes([meta_compression]) + struct.pack("<q", offset) + leb(length)
        entries.append(
            net_string(column["name"]) + column["codec"] + bytes([column["compression"]]) + leb(column["rows_per_block"])
            + struct.pack("<qq", lookup_offset, metadata_offset)
        )  # fmt: skip
    toc = len(body)
    body += b"".join(entries)
    tail = len(body)
    body += b"\0BVD\0LMC"
    struct.pack_into("<8sQQqqqi", body, 0, b"CML\0DVB\0", version, version, toc, tail, rows, len(columns))
    return bytes(body)


def rich_idv():
    """Every decoded codec, two blocks for one column, sparse/variable vectors, all compression kinds, metadata."""
    f32 = lambda values: struct.pack(f"<{len(values)}f", *values)  # noqa: E731
    i32 = lambda values: struct.pack(f"<{len(values)}i", *values)  # noqa: E731
    columns = [
        dict(name="score", codec=codec("Single"), rows_per_block=3, compression=1,
             blocks=[f32([1.5, -2.0, 0.25]), f32([4.0, 8.0])],
             metadata=[("IsNormalized", codec("Boolean"), bool_block([True]), 0)]),
        dict(name="label", codec=codec("TextSpan"), rows_per_block=5, compression=2,
             blocks=[text_block(["caf\u00e9", None, "", "\U0001f600x", "z"])]),
        dict(name="flag", codec=codec("Boolean"), rows_per_block=5, compression=0,
             blocks=[bool_block([True, False, True, True, False])]),
        dict(name="old", codec=codec("DvBool"), rows_per_block=5, compression=1,
             blocks=[dvbool_block([True, None, False, True, None])]),
        dict(name="features", codec=vbuffer_codec(codec("Single"), [3]), rows_per_block=5, compression=1,
             blocks=[vbuffer_block([[1.0, 2.0, 3.0], (3, [1], [9.0]), [0.0, 0.0, 0.5], (3, [], []), (3, [0, 2], [1.0, 2.0])], 3, f32)],
             metadata=[("SlotNames", vbuffer_codec(codec("TextSpan"), [3]), vbuffer_block([["a", "b", "c"]], 3, text_block), 1),
                       ("CategoricalSlotRanges", vbuffer_codec(codec("Int32"), [1, 2]), vbuffer_block([[0, 2]], 2, i32), 2)]),
        dict(name="ragged", codec=vbuffer_codec(codec("Int32"), [0]), rows_per_block=5, compression=1,
             blocks=[vbuffer_block([[1], [2, 3], [], (4, [3], [7]), [5, 6, 7]], 0, i32)]),
        dict(name="key", codec=key2_codec(codec("UInt32"), 10), rows_per_block=5, compression=1,
             blocks=[struct.pack("<5I", 0, 1, 9, 3, 10)]),
        dict(name="when", codec=codec("DateTimeOffset"), rows_per_block=5, compression=1,
             blocks=[struct.pack("<5h5q", 0, 60, -300, 0, 840, 1, 2, 3, 4, 5)]),
    ]  # fmt: skip
    return idv_file(columns, rows=5)
