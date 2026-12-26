"""TensorFlow's sorted tables, written with the standard library only (deterministic).

``sliced.index`` with its data and ``sliced.ckpt`` were written by TensorFlow 2.x; their bytes are those of
``packages/thirdparty_pparse/tests/unit/fixtures_tf_table.py``. The others are made here."""

import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from snappy import masked, raw as snappy, varint  # noqa: E402

MAGIC = bytes.fromhex("57fb808b247547db")
V1_SLICED = bytes.fromhex(
    "00002d0a2b0a250a0573706c697412081202080412020802180322060a0210020a0022080a04080210020a0012020801"
    "000e190073706c6974000101028082807f12170a0573706c697412060a0210020a001a063a04000102030a041b828280"
    "7f12190a0573706c697412080a04080210020a001a063a04040506070000000001000000008609e35500000000010000"
    "0000c0f2a1b000010301008401000000000100000000194186a289010896010f00000000000000000000000000000000"
    "00000000000000000000000000000000000057fb808b247547db"
)
V2_SLICED = bytes.fromhex(
    "00000608011a020801000e130073706c6974000101028082807f0803120812020802120208022810358ef1dd1d0a0415"
    "8282807f080312081202080212020802201028103526a0b48600051e73706c69740803120812020804120208023a060a"
    "0210020a003a080a04080210020a00000000000100000000d07c1322000000000100000000c0f2a1b000010274007700"
    "000000010000000099ee30837c0889010e00000000000000000000000000000000000000000000000000000000000000"
    "0000000057fb808b247547db"
)
V2_SLICED_SHARD = bytes.fromhex("0000000001000000020000000300000004000000050000000600000007000000")


def block(entries, compress=False, every=16, damage=False):
    """A block with its trailer: entries of (key, value) in order."""
    out, restarts, last = bytearray(), [], b""
    for i, (key, value) in enumerate(entries):
        shared = 0
        if i % every:
            while shared < min(len(key), len(last)) and key[shared] == last[shared]:
                shared += 1
        else:
            restarts.append(len(out))
        out += varint(shared) + varint(len(key) - shared) + varint(len(value)) + key[shared:] + value
        last = key
    restarts = restarts or [0]
    out += struct.pack("<%dI" % (len(restarts) + 1), *restarts, len(restarts))
    body = snappy(bytes(out)) if compress else bytes(out)
    kind = bytes([1 if compress else 0])
    crc = masked(body + kind)
    if damage:
        body = body[:5] + bytes([body[5] ^ 1]) + body[6:]
    return body + kind + struct.pack("<I", crc), len(body)


def table(entries, per_block=20, compress=lambda i: i % 2 == 1, index_compressed=False, damage=()):
    out, index = bytearray(), []
    for i in range(0, len(entries), per_block):
        part, n = i // per_block, entries[i : i + per_block]
        data, size = block(n, compress(part), damage=part in damage)
        index.append((n[-1][0], varint(len(out)) + varint(size)))
        out += data
    meta, meta_size = block([])
    meta_at = len(out)
    out += meta
    data, size = block(index, index_compressed, every=1)
    footer = varint(meta_at) + varint(meta_size) + varint(len(out)) + varint(size)
    return bytes(out + data + footer.ljust(40, b"\0") + MAGIC)


def field(number, value):
    if isinstance(value, bytes):
        return varint(number << 3 | 2) + varint(len(value)) + value
    return varint(number << 3) + varint(value) if value else b""


def shape(dims):
    return b"".join(field(2, field(1, d) ) if d else field(2, b"") for d in dims)


def bundle(tensors, shards=1, big=False, **options):
    """An index and its data files, of {name: (type number, shape, bytes)}; tensors go to the shards in turn."""
    data = [bytearray() for _ in range(shards)]
    entries = [(b"", field(1, shards) + field(2, int(big)) + field(3, field(1, 1)))]
    for i, (name, (kind, dims, raw)) in enumerate(sorted(tensors.items())):
        s = i % shards
        crc = varint(6 << 3 | 5) + masked(raw).to_bytes(4, "little")
        entries.append((name.encode(), field(1, kind) + field(2, shape(dims)) + field(3, s) + field(4, len(data[s])) + field(5, len(raw)) + crc))
        data[s] += raw
    return table(entries, **options), [bytes(d) for d in data]


def floats(n):
    return struct.pack("<%df" % n, *(i / 4 for i in range(n)))


def model():
    tensors = {"layer_%d/kernel" % i: (1, [3, i + 1], floats(3 * i + 3)) for i in range(30)}
    tensors |= {"layer_%d/bias" % i: (19, [i + 1], bytes(range(2 * i + 2))) for i in range(30)}
    tensors["step"] = (9, [], (1234).to_bytes(8, "little"))
    tensors["empty"] = (3, [0, 5], b"")
    return tensors


def write(name, data):
    (ROOT / name).write_bytes(data)


if __name__ == "__main__":
    write("sliced.ckpt", V1_SLICED)
    write("sliced.index", V2_SLICED)
    write("sliced.data-00000-of-00001", V2_SLICED_SHARD)
    index, data = bundle(model(), shards=2)
    write("bundle.index", index)
    for i, d in enumerate(data):
        write("bundle.data-%05d-of-%05d" % (i, len(data)), d)
    rows = [(b"key %03d" % i, b"value %d " % i * (i % 7)) for i in range(90)]
    write("plain.sst", table(rows, index_compressed=True, damage={2}))
