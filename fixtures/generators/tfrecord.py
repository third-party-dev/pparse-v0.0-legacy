"""TFRecord files: records, and events for TensorBoard."""

import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))


def crc32c(data):
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = crc >> 1 ^ (0x82F63B78 if crc & 1 else 0)
    return crc ^ 0xFFFFFFFF


def masked(data):
    c = crc32c(data)
    return struct.pack("<I", ((c >> 15 | c << 17 & 0xFFFFFFFF) + 0xA282EAD8) & 0xFFFFFFFF)


def frame(payload):
    n = struct.pack("<Q", len(payload))
    return n + masked(n) + payload + masked(payload)


def varint(n):
    n &= (1 << 64) - 1
    out = b""
    while n > 127:
        out, n = out + bytes([n & 127 | 128]), n >> 7
    return out + bytes([n])


def field(number, x):
    """A field of a message: int varint, float double, or bytes."""
    if isinstance(x, int):
        return varint(number << 3) + varint(x)
    if isinstance(x, float):
        return varint(number << 3 | 1) + struct.pack("<d", x)
    x = x.encode() if isinstance(x, str) else x
    return varint(number << 3 | 2) + varint(len(x)) + x


def example(value):
    """An Example with the feature ``id``."""
    feature = field(3, field(1, varint(value)))
    return field(1, field(1, field(1, "id") + field(2, feature)))


def event(time, step, what, more=b""):
    return field(1, time) + (field(2, step) if step else b"") + what + more


def scalar(tag, value):
    return field(5, field(1, field(1, tag) + varint(2 << 3 | 5) + struct.pack("<f", value)))


def histogram(tag, limits, counts):
    doubles = lambda v: struct.pack("<%dd" % len(v), *v)  # noqa: E731
    h = field(1, limits[0]) + field(2, limits[-1]) + field(3, float(sum(counts))) + field(6, doubles(limits)) + field(7, doubles(counts))
    return field(5, field(1, field(1, tag) + field(5, h)))


def fixture(name):
    with open(os.path.join(HERE, "..", name), "rb") as f:
        return f.read()


#: The two first are what TensorFlow 2.22.0 wrote for ids 7 and 128 (FORMAT-tfrecord.md), the others its opaque.tfrecord.
RECORDS = [example(7), example(128), b"", b"\xff\0raw"]


def records():
    return b"".join(map(frame, RECORDS))


def events():
    t = 1.7e9
    return b"".join(
        map(
            frame,
            [
                event(t, 0, field(3, "brain.Event:2"), field(10, field(1, "generators/tfrecord.py"))),
                event(t + 0.25, 0, field(4, fixture("frozen.pb"))),
                event(t + 0.5, 0, field(9, fixture("model.ckpt.meta"))),
                event(t + 1, 1, scalar("loss", 0.5)),
                event(t + 2, 300, scalar("loss", 0.25)),
                event(t + 2, 300, histogram("w", [-1.0, 0.0, 1.0], [0.0, 3.0, 5.0])),
                event(t + 3, -1, field(7, field(1, 2))),
            ],
        )
    )


if __name__ == "__main__":
    for name, data in (("records.tfrecord", records()), ("events.out.tfevents.1700000000.host", events())):
        with open(os.path.join(HERE, "..", name), "wb") as f:
            f.write(data)
        print(name, len(data))
