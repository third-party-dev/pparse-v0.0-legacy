"""The tfrecord parser: records and checksums as in the current pparse (its tests and lab have the files TensorFlow wrote), the events
of TensorBoard, and damaged files."""

import json
import os
import struct
import sys
import tempfile
import unittest

from tests.test_formats import both, errors, nodes, opened, read
from tests.test_truncation import FIXTURES

sys.path.insert(0, os.path.join(FIXTURES, "generators"))
import tfrecord as make  # noqa: E402

LAB = os.path.join(FIXTURES, "..", "..", "thirdparty_pparse", "tests", "labs", "tfrecord", "observations.json")
EVENTS = os.path.join(FIXTURES, "events.out.tfevents.1700000000.host")
RECORDS = os.path.join(FIXTURES, "records.tfrecord")


class TfRecord(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = d.name

    def file(self, data, name="a.tfrecord"):
        path = os.path.join(self.dir, name)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def look(self, data, name="a.tfrecord"):
        r, n = opened(self.file(data, name), "ns+tfrecord:")
        return dict(getattr(r.store.node(n).value, "pairs", ())), [(v["checksum"], len(e)) for v, e in nodes(r, n, "record")], errors(r, n)

    def test_frames_of_the_lab(self):
        with open(LAB) as f:
            lab = json.load(f)["streams"]
        for name, data in (("examples.tfrecord", make.RECORDS[:2]), ("opaque.tfrecord", make.RECORDS[2:]), ("large.tfrecord", None)):
            data = b"".join(map(make.frame, data)) if data else None
            if data is None:
                (a, b) = lab[name]["frames"]
                data = make.frame(b"a" * (a["payload"][1] - a["payload"][0])) + make.frame(b"tail")
            r, n = opened(self.file(data), "ns+tfrecord:")
            have = [(r.store.node(c).span.offset, r.store.node(c).span.offset + r.store.node(c).span.length, dict(r.store.node(c).value.pairs)) for c in r.store.children(n)]
            self.assertEqual([[a, b] for a, b, _ in have], [f["payload"] for f in lab[name]["frames"]])
            if name != "large.tfrecord":
                self.assertEqual(["0x%08x" % v["crc32c"] for _, _, v in have], [f["payload_crc"] for f in lab[name]["frames"]])
            self.assertEqual({v["checksum"] for _, _, v in have}, {"verified"})

    def test_records(self):
        self.assertEqual([read(opened(RECORDS, "ns+tfrecord:")[0], RECORDS, "ns+tfrecord:/%d" % i) for i in range(4)], make.RECORDS)
        self.assertEqual(read(opened(RECORDS, "ns+tfrecord:")[0], RECORDS + "#ns+tfrecord:/1", "ns+tf-example:/features/feature/0/value/int64_list/value"), b"\x80\x01")

    def test_events(self):
        r, n = opened(EVENTS, "ns+tfrecord:")
        self.assertEqual(dict(r.store.node(n).value.pairs), {"format": "events", "version": 2})
        plain = lambda v: struct.unpack(">f" if v.width == 32 else ">d", v.bits.to_bytes(v.width // 8, "big"))[0] if hasattr(v, "bits") else v  # noqa: E731
        have = [(plain(v["wall_time"]), v["step"], v["what"]) for v, _ in nodes(r, n, "record")]
        t = 1.7e9
        want = [(t, 0, "file_version"), (t + 0.25, 0, "graph_def"), (t + 0.5, 0, "meta_graph_def"), (t + 1, 1, "summary"), (t + 2, 300, "summary"), (t + 2, 300, "summary"), (t + 3, -1, "session_log")]
        self.assertEqual(have, want)
        for part, value in (("0#ns+tf-event:/source_metadata/writer", "generators/tfrecord.py"), ("1/graph_def#ns+tf-graph:/node/3/op", "Shape"), ("2/meta_graph_def#ns+tf-meta-graph:/graph_def/node/0/name", "x"), ("4#ns+tf-event:/summary/value/0/simple_value", 0.25), ("5#ns+tf-event:/summary/value/0/tag", "w")):
            r, n = opened(EVENTS, "ns+tfrecord:/" + part)
            self.assertEqual(plain(r.store.node(n).value), value, part)

    def test_damaged(self):
        ok = make.records()
        a = len(make.frame(make.RECORDS[0]))
        self.assertEqual(self.look(b""), ({}, [], []))
        about, records, wrong = self.look(ok[: a - 1] + bytes([ok[a - 1] ^ 1]) + ok[a:])
        self.assertEqual((records, wrong), ([("mismatch", 1)] + [("verified", 0)] * 3, []))
        about, records, wrong = self.look(ok[: a + 3] + b"X" + ok[a + 4 :])
        self.assertEqual((len(records), [c for c, _ in wrong]), (1, ["malformed"]))
        n = struct.pack("<Q", (1 << 64) - 1)
        self.assertEqual([c for c, _ in self.look(n + make.masked(n))[2]], ["truncated"])
        self.assertEqual([c for c, _ in self.look(b"no records here")[2]], ["unsupported"])
        # The first event does not have its checksum: then it is not known that these are events.
        events = make.events()
        self.assertEqual(self.look(events[:15] + b"X" + events[16:])[0], {"format": "records"})

    def test_long_records(self):
        with_crc = lambda b, crc: struct.pack("<Q", len(b)) + make.masked(struct.pack("<Q", len(b))) + b + crc  # noqa: E731
        zeros = bytes(1 << 16)
        crc = make.masked(zeros)
        data = with_crc(zeros, crc) + with_crc(zeros, b"1234") + with_crc(zeros, crc)
        self.assertEqual(self.look(data)[1], [("verified", 0), ("mismatch", 1), ("verified", 0)])
        big = with_crc(bytes((16 << 20) - 10), b"1234")
        self.assertEqual(self.look(big + make.records())[1], [("mismatch", 1), ("unverified", 0), ("unverified", 0), ("verified", 0), ("verified", 0)])

    def test_both_hosts(self):
        damaged = self.file(make.records()[:-3], "cut.tfrecord")
        both(self, ["ns+tfrecord:/1"], [RECORDS, EVENTS, damaged], whole=True)
        both(self, ["ns+tfrecord:/2/meta_graph_def#ns+tf-meta-graph:/graph_def/node/1"], [EVENTS])


if __name__ == "__main__":
    unittest.main()
