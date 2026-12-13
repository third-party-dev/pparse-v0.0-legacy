"""Generate TFRecord research specimens and cross-check them with TensorFlow."""

import argparse
import gzip
import hashlib
import json
import struct
import zlib
from pathlib import Path

import tensorflow as tf
from tensorflow.core.protobuf.meta_graph_pb2 import MetaGraphDef
from tensorflow.core.util.event_pb2 import Event, SourceMetadata


def crc32c(data):
    crc = 0xFFFFFFFF
    for value in data:
        crc ^= value
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
    return crc ^ 0xFFFFFFFF


def masked_crc32c(data):
    crc = crc32c(data)
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inspect_frames(stream):
    payloads = []
    frames = []
    offset = 0
    while offset < len(stream):
        payload_start = offset + 12
        length, header_crc = struct.unpack_from("<QI", stream, offset)
        payload_end = payload_start + length
        assert payload_end + 4 <= len(stream)
        (payload_crc,) = struct.unpack_from("<I", stream, payload_end)
        payload = stream[payload_start:payload_end]
        assert header_crc == masked_crc32c(stream[offset : offset + 8])
        assert payload_crc == masked_crc32c(payload)
        payloads.append(payload)
        frames.append(
            {
                "frame": [offset, payload_end + 4],
                "payload": [payload_start, payload_end],
                "length_crc": f"{header_crc:#010x}",
                "payload_crc": f"{payload_crc:#010x}",
            }
        )
        offset = payload_end + 4
    return payloads, frames


def tf_read(path, compression=""):
    options = tf.io.TFRecordOptions(compression_type=compression)
    return tf.compat.v1.io.tf_record_iterator(str(path), options=options)


def serialize(message):
    return message.SerializeToString(deterministic=True)


def graph_events():
    with tf.Graph().as_default() as graph:
        value = tf.constant([2, 3], name="input")
        tf.identity(value, name="output")
    graph_def = graph.as_graph_def()
    meta_graph = MetaGraphDef(graph_def=graph_def)
    return [
        Event(
            wall_time=1.0,
            file_version="brain.Event:2",
            source_metadata=SourceMetadata(writer="tfrecord-research"),
        ),
        Event(wall_time=2.0, step=1, graph_def=serialize(graph_def)),
        Event(wall_time=3.0, step=2, meta_graph_def=serialize(meta_graph)),
    ]


def graph_payload_span(payload, tag, child):
    # In these deterministic specimens the graph field is the last field.
    start = len(payload) - len(child)
    prefix = bytes((tag,))
    size = len(child)
    while size >= 128:
        prefix += bytes(((size & 127) | 128,))
        size >>= 7
    prefix += bytes((size,))
    assert payload[start - len(prefix) : start] == prefix
    assert payload[start:] == child
    return [start, len(payload)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--public-event", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    assert crc32c(b"123456789") == 0xE3069283
    observations = {"tensorflow": tf.__version__, "streams": {}, "mutations": {}}

    def record(path, compression=""):
        physical = path.read_bytes()
        decompress = {"GZIP": gzip.decompress, "ZLIB": zlib.decompress}
        stream = decompress[compression](physical) if compression else physical
        payloads, frames = inspect_frames(stream)
        assert list(tf_read(path, compression)) == payloads
        observations["streams"][path.name] = {
            "compression": compression or "raw",
            "physical_size": len(physical),
            "physical_sha256": digest(physical),
            "stream_size": len(stream),
            "stream_sha256": digest(stream),
            "frames": frames,
        }
        return payloads

    def write(name, payloads, compression=""):
        path = args.output / name
        with tf.io.TFRecordWriter(str(path), options=compression) as writer:
            for payload in payloads:
                writer.write(payload)
        assert record(path, compression) == payloads
        return path

    examples = [
        serialize(
            tf.train.Example(
                features=tf.train.Features(feature={"id": tf.train.Feature(int64_list=tf.train.Int64List(value=[i]))})
            )
        )
        for i in (7, 128)
    ]
    raw = write("examples.tfrecord", examples).read_bytes()
    gzip_path = write("examples.tfrecord.gz", examples, "GZIP")
    zlib_path = write("examples.tfrecord.zlib", examples, "ZLIB")
    assert gzip.decompress(gzip_path.read_bytes()) == raw
    assert zlib.decompress(zlib_path.read_bytes()) == raw
    assert [
        list(tf.train.Example.FromString(payload).features.feature["id"].int64_list.value)
        for payload in tf_read(args.output / "examples.tfrecord")
    ] == [[7], [128]]
    write("opaque.tfrecord", [b"", b"\xff\x00raw"])
    write("large.tfrecord", [bytes(range(256)) * 32, b"next"])
    write("empty.tfrecord", [])
    legacy = write("legacy.tfevents", [serialize(Event(file_version="brain.Event:1"))])
    assert [e.file_version for e in tf.compat.v1.train.summary_iterator(str(legacy))] == ["brain.Event:1"]

    events = graph_events()
    event_bytes = [serialize(event) for event in events]
    event_path = write("events.out.tfevents.research", event_bytes)
    decoded = list(tf.compat.v1.train.summary_iterator(str(event_path)))
    assert decoded == events
    graph = tf.compat.v1.GraphDef.FromString(decoded[1].graph_def)
    meta = MetaGraphDef.FromString(decoded[2].meta_graph_def)
    assert meta.graph_def == graph
    assert [(n.name, n.op, list(n.input)) for n in graph.node] == [
        ("input", "Const", []),
        ("output", "Identity", ["input"]),
    ]
    observations["event"] = {
        "version": decoded[0].file_version,
        "source": decoded[0].source_metadata.writer,
        "graph_def": graph_payload_span(event_bytes[1], 0x22, decoded[1].graph_def),
        "meta_graph_def": graph_payload_span(event_bytes[2], 0x4A, decoded[2].meta_graph_def),
        "nodes": [[n.name, n.op, list(n.input)] for n in graph.node],
    }

    first_end = 16 + len(examples[0])
    mutations = {
        "length-crc": (8, len(raw), True),
        "payload-byte": (12, len(raw), True),
        "payload-crc": (first_end - 4, len(raw), True),
        "partial-header": (None, first_end + 9, False),
        "partial-payload": (None, first_end + 13, True),
        "partial-trailer": (None, len(raw) - 1, True),
        "clean-prefix": (None, first_end, False),
    }
    for name, (flip, size, expect_error) in mutations.items():
        specimen = bytearray(raw[:size])
        if flip is not None:
            specimen[flip] ^= 1
        path = args.output / f"{name}.tfrecord"
        path.write_bytes(specimen)
        yielded = []
        try:
            for payload in tf_read(path):
                yielded.append(payload)
        except tf.errors.DataLossError:
            outcome = "DataLossError"
        else:
            outcome = "EOF"
        assert (outcome == "DataLossError") == expect_error, (name, outcome)
        assert yielded == (examples[:1] if flip is None else [])
        observations["mutations"][name] = {
            "size": size,
            "flipped_byte_offset": flip,
            "records_yielded": len(yielded),
            "outcome": outcome,
        }

    if args.public_event:
        record(args.public_event)
        events = list(tf.compat.v1.train.summary_iterator(str(args.public_event)))
        assert len(events) == 1 and events[0].file_version == "brain.Event:2"

    print(json.dumps(observations, indent=2))


if __name__ == "__main__":
    main()
