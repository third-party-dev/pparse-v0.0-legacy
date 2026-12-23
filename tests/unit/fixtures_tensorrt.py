"""Small generated TensorRT envelope fixtures with opaque synthetic bodies."""

import json
import struct

PTRT_TRAILER = bytes.fromhex("8f 8b 8d 8b")
FTRT_TRAILER = bytes.fromhex("99 8b 8d 8b")


def ptrt(revision=0, body=None):
    if body is None:
        body = b"graph" + (b"\0" * 4 if revision == 0x60 else PTRT_TRAILER)
    formats = {
        0: ("<4sIIIQ", (b"ptrt", revision, 0xE4, 0, len(body))),
        0x60: ("<4sIIQI", (b"ptrt", revision, 0xD6, len(body), 0x166CF9F6)),
        0xEF: ("<4sIQI", (b"ptrt", revision, len(body), 0)),
        0xF0: ("<4sIQI", (b"ptrt", revision, len(body), 0)),
    }
    fmt, fields = formats[revision]
    return struct.pack(fmt, *fields) + body


def ftrt(sections, word=b"rtrt", producer=b"\x0a\x08\x00\x2b"):
    directory = bytearray()
    start = 32 + 24 * len(sections)
    payload = bytearray()
    for tag, body in sections:
        offset = start + len(payload)
        directory.extend(struct.pack("<4sIQQ", tag, 0, offset, len(body)))
        payload.extend(body)
        payload.extend(bytes(-len(payload) % 8))
    length = start + len(payload) + len(FTRT_TRAILER)
    return struct.pack("<4sIQQ4s4s", b"ftrt", 0, len(sections), length, producer, word) + directory + payload + FTRT_TRAILER


def wrapped(plan, metadata=None):
    obj = {"version": "8.4.115", "names": {"0": "café"}} if metadata is None else metadata
    raw = json.dumps(obj).encode("ascii")
    return struct.pack("<i", len(raw)) + raw + plan


def pe_image():
    # Minimal PE32+ header, one file-backed section and no certificate/overlay.
    image = bytearray(520)
    image[:2] = b"MZ"
    struct.pack_into("<I", image, 60, 64)
    struct.pack_into("<4sHH12xHH", image, 64, b"PE\0\0", 0x8664, 1, 240, 0x2022)
    optional = 88
    struct.pack_into("<H", image, optional, 0x20B)
    struct.pack_into("<I", image, optional + 60, 512)
    struct.pack_into("<I", image, optional + 108, 16)
    struct.pack_into("<8sIIII", image, optional + 240, b".text", 8, 4096, 8, 512)
    image[512:] = b"PE_BYTES"
    return bytes(image)


def modern_plan():
    return ftrt([(b"NAEL", pe_image()), (b"NGNE", ptrt(0xF0)), (b"THGW", b"weights")],
                word=b"qtrt", producer=b"\x0a\x0d\x03\x09")


def ngne_tensor(name, dims, revision, dtype=0):
    name = name.encode()
    tag32 = bytes.fromhex("07 80 01 00")
    tag64 = bytes.fromhex("09 80 01 00")
    rank = len(dims)
    modern = revision == 0xF0
    start = bytes.fromhex("9f 80 01 00 26 80 01 00 07 80 01 00 01 00 00 00 35 80 01 00")
    names = (bytes.fromhex("18 80 01 00") + struct.pack("<Q", len(name))
             + bytes.fromhex("01 80 0c 80 01 00") + struct.pack("<Q", len(name)) + name)
    fields = (bytes.fromhex("37 80 01 00 03 80 01 00 00 0e 80 01 00 07 80 01 00")
              + struct.pack("<I", dtype) + bytes.fromhex("03 80 01 00 00 01 80")
              + tag64 + struct.pack("<9q", 8, 16, 4, 1, 0, 0, 0, 0, 0))
    fields += tag32 + bytes.fromhex("00 00 00 80 c8 7f")
    shape = (bytes.fromhex("ea 80 01 00" if modern else "11 80 01 00")
             + tag32 + struct.pack("<I", rank) + b"\x01\x80" + (tag64 if modern else tag32)
             + struct.pack("<Q", rank) + struct.pack("<" + ("q" if modern else "i") * rank, *dims)
             + bytes.fromhex("15 7f" if modern else "ee 7f"))
    return start + names + fields + shape + b"\xb8\x7f\xca\x7f\x60\x7f"


def tagged_fatbin(size_override=None):
    entry = struct.pack("<HHIQ", 2, 0x101, 16, 8) + b"OPAQCODE"
    blob = struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(entry)) + entry
    return struct.pack(">I", len(blob) if size_override is None else size_override) + blob


def payload_plan(revision=0xF0, count=2, prefix=b"", suffix=b""):
    body = (bytes.fromhex("08 80 01 00") + struct.pack("<Q", count)
            + ngne_tensor("images", [1, 3, 4, 4], revision)
            + ngne_tensor("scores", [-9, 16], revision, dtype=1)
            + bytes.fromhex("09 80 01 00") + bytes(8)
            + prefix + tagged_fatbin(44) + tagged_fatbin() + suffix + PTRT_TRAILER)
    return ftrt([(b"NGNE", ptrt(revision, body)), (b"THGW", b"unmapped bytes")])


# ----- the tagged object stream of a raw revision-0 plan body -----
def tag(kind):
    return struct.pack("<H", kind) + b"\x01\x00"


def close(kind):
    return struct.pack("<H", ~kind & 0xFFFF)


def scalar(kind, fmt, value):
    return tag(kind) + struct.pack(fmt, value)


def array(element, count):
    return b"\x01\x80" + struct.pack("<H", element) + b"\x01\x00" + struct.pack("<Q", count)


def string(text, count=None):
    data = text.encode()
    return tag(0x8018) + struct.pack("<Q", len(data)) + array(0x800C, len(data) if count is None else count) + data


def obj(kind, *parts):
    return tag(kind) + b"".join(parts) + close(kind)


def ints(values, wide=False):
    """Revision 0 keeps i32 sizes in 0x8011; 0xF0 keeps i64 sizes in 0x80ea."""
    kind, element, code = (0x80EA, 0x8009, "q") if wide else (0x8011, 0x8007, "i")
    count = len(values)
    return obj(kind, scalar(0x8007, "<i", count), array(element, count), struct.pack(f"<{count}{code}", *values))


def stream_tensor(name, shape, modern=False):
    """One element of an array of tensors: no opening tag, the complement closes it."""
    return string(name) + ints([0] * len(shape), modern) + ints(shape, modern) + close(0x8069 if modern else 0x806C)


def stream_layer(kind, name, inputs, outputs, inputs_declared=None, origin=None):
    """With ``origin`` the record has the newer form: 0x8069 tensors, i64 sizes and an origin string after the name."""
    modern = origin is not None
    element = 0x8069 if modern else 0x806C
    return obj(
        kind,
        scalar(0x8008, "<Q", len(inputs) if inputs_declared is None else inputs_declared),
        array(element, len(inputs)),
        *[stream_tensor(*tensor, modern=modern) for tensor in inputs],
        scalar(0x8008, "<Q", len(outputs)),
        array(element, len(outputs)),
        *[stream_tensor(*tensor, modern=modern) for tensor in outputs],
        string(name),
        string(origin) if modern else b"",
        tag(0x800F),  # a marker: no body and no close of its own
        scalar(0x8007, "<i", 1),
    )


STREAM_LAYERS = (
    (0x8094, "conv", [("images", [1, 3, -28, -29])], [("a", [1, 16, -1, -2])]),
    (0x8089, "left", [("a", [1, 16, -1, -2])], [("c", [1, 32, -1, -2])]),
    (0x8089, "right", [("a", [1, 16, -1, -2])], [("c", [1, 32, -1, -2])]),
    (0x808A, "head", [("c", [1, 32, -1, -2])], [("output0", [1, 84, -3])]),
)
STREAM_BLOB = b"weights and kernels " * 3


def tagged_body(inner=None, blob=STREAM_BLOB):
    """A blob, an array of an unknown 4-byte type, the layers, then a bool and the u32 that holds the trailer."""
    if inner is None:
        inner = b"".join(stream_layer(*layer) for layer in STREAM_LAYERS)
    return (
        obj(0x80BB, tag(0x8009) + struct.pack("<q", len(blob)) + blob)
        + obj(0x8034, array(0x80C1, 2) + b"\0" * 8 + inner)
        + scalar(0x800A, "<?", True)
        + tag(0x8006)
        + PTRT_TRAILER
    )


def tagged_plan(inner=None, blob=STREAM_BLOB):
    return ptrt(0, tagged_body(inner, blob))


MODERN_ORIGINS = ("[ONNX Layer: /m/conv/Conv]\x1e[ONNX Layer: /m/act/Sigmoid]", "")


def modern_tagged_plan():
    """An ftrt plan whose NGNE section holds a revision-0xF0 ptrt with two newer-form layers."""
    inner = stream_layer(0x8082, "conv", [("images", [1, 3, 8, 8])], [("a", [1, 4, 8, 8])], origin=MODERN_ORIGINS[0])
    inner += stream_layer(0x807C, "copy", [("a", [1, 4, 8, 8])], [("output0", [1, 4, 8, 8])], origin=MODERN_ORIGINS[1])
    return ftrt([(b"NGNE", ptrt(0xF0, tagged_body(inner, blob=b"")))])
