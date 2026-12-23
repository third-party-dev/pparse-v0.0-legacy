"""Derived sources with a mock codec (``xor``: every byte xor 0x55); port of pparse-core/tests/derive.rs.
params: ``{"chunk": n, "cp": 0/1, "hole_at": n}``."""

import unittest
from dataclasses import replace

from thirdparty.pparse import msg
from thirdparty.pparse.cbor import PairMap, Span
from thirdparty.pparse.driver import DONE, Config, Driver, Plugins, Sources, Unlimited
from thirdparty.pparse.store import Store, final, UNKNOWN

KEY = 0x55


class XorCtx:
    def __init__(self):
        self.params = None

    def step(self, data):
        i = msg.decode_input(data)
        if isinstance(i.fixed, msg.FixedFull):
            self.params = dict(i.fixed.value.pairs) if i.fixed.value is not None else {}
        p = self.params
        chunk, cp, hole_at = p.get("chunk", 4), p.get("cp", 0) == 1, p.get("hole_at")
        pos = i.state if isinstance(i.state, int) else i.span.offset
        ops, requests, state = [], [], i.state
        if not i.windows:
            requests.append(msg.BytesReq(1, [msg.Range(i.span.source, pos, chunk)]))
            status = msg.Wait()
        elif len(i.windows[0].data) == 0:
            status = msg.Done(pos - i.span.offset)
        else:
            w = i.windows[0]
            if hole_at is not None and w.range.offset // chunk == hole_at:
                ops.append(msg.HoleOp(len(w.data), msg.StepError("malformed", "bad chunk")))
                out = b""
            else:
                out = bytes(b ^ KEY for b in w.data)
            n = pos + len(w.data)
            if cp and len(out) == chunk:
                ops.append(msg.EmitOp(out, msg.Checkpoint(n, n)))
            elif out:
                ops.append(msg.EmitOp(out, None))
            state = n
            status = msg.Again()
        return msg.encode_output(msg.Output(state, ops, requests, status))


class Plug(Plugins):
    def __init__(self, derive):
        self.derive = derive
        self.answer = None

    def version(self, _):
        return "1"

    def context(self, parser):
        plug = self
        if parser == "xor":
            return XorCtx()

        class Probe:
            def step(self, data):
                i = msg.decode_input(data)
                if not i.replies:
                    return msg.encode_output(msg.Output(None, [], [plug.derive], msg.Wait()))
                plug.answer = i.replies[0].result.source
                return msg.encode_output(msg.Output(None, [], [], msg.Done(0)))

        return Probe()


class Doc(Sources):
    def __init__(self, data):
        self.data = data

    def read_up_to(self, r):
        return bytes(self.data[min(r.offset, len(self.data)):min(r.offset + r.length, len(self.data))])


def inp(n):
    return bytes(i * 7 % 251 for i in range(n))


def decoded(n):
    return bytes(b ^ KEY for b in inp(n))


class Rig:
    def __init__(self, n, params, config=Config()):
        store = Store()
        store.source_add("file:///in.bin", "file", final(n))
        plug = Plug(msg.DeriveReq(1, "xor", params, [Span(1, 0, n)]))
        self.d = Driver(store, plug, Doc(inp(n)), Unlimited(), config)
        root = self.d.add_root("probe", None, None, Span(1, 0, 4))
        assert self.d.load(root) == DONE
        self.derived = plug.answer


def params(chunk, cp=False, hole_at=None):
    p = {"chunk": chunk, "cp": int(cp)}
    if hole_at is not None:
        p["hole_at"] = hole_at
    return PairMap(p.items())


class Derive(unittest.TestCase):
    def test_derived_data_is_the_codec_output_and_the_end_becomes_final(self):
        r = Rig(100, params(8))
        self.assertEqual(r.d.store.source(r.derived).end, UNKNOWN)
        self.assertEqual(r.d.read_range(Span(r.derived, 0, 100)), decoded(100))
        self.assertEqual(r.d.read_range(Span(r.derived, 90, 50)), decoded(100)[90:])
        e = r.d.derived_finish(r.derived)
        self.assertEqual((e.length, e.consumed, e.error), (100, 100, None))
        self.assertEqual(r.d.store.source(r.derived).end, final(100))

    def test_the_derived_source_is_named_after_its_input_and_codec(self):
        r = Rig(100, params(8))
        s = r.d.store.source(r.derived)
        self.assertEqual((s.unipath, s.kind, s.derivation.codec), ("file:///in.bin#dat+xor:/", "derived", "xor"))

    def test_decoding_is_lazy(self):
        r = Rig(10_000, params(16))
        self.assertEqual(r.d.read_range(Span(r.derived, 0, 20)), decoded(10_000)[:20])
        self.assertLessEqual(r.d.derived_stats(r.derived).decoded, 48)
        self.assertEqual(r.d.store.source(r.derived).end, UNKNOWN)

    def test_a_read_behind_the_window_resumes_from_the_nearest_checkpoint(self):
        n = 4000
        r = Rig(n, params(16, True), replace(Config(), derived_keep=64))
        self.assertEqual(r.d.read_range(Span(r.derived, n - 32, 32)), decoded(n)[n - 32:])
        first = r.d.derived_stats(r.derived).decoded
        self.assertEqual(first, n)
        self.assertGreaterEqual(len(r.d.store.source(r.derived).checkpoints), 200)
        self.assertEqual(r.d.read_range(Span(r.derived, 2000, 10)), decoded(n)[2000:2010])
        st = r.d.derived_stats(r.derived)
        self.assertEqual(st.resumes, 1)
        self.assertLessEqual(st.decoded - first, 32)
        self.assertEqual(r.d.read_range(Span(r.derived, 0, 10)), decoded(n)[:10])
        self.assertEqual(r.d.derived_stats(r.derived).resumes, 2)

    def test_without_checkpoints_a_read_behind_the_window_decodes_from_the_start(self):
        n = 1000
        r = Rig(n, params(16), replace(Config(), derived_keep=32))
        r.d.read_range(Span(r.derived, 900, 100))
        first = r.d.derived_stats(r.derived).decoded
        self.assertEqual(r.d.read_range(Span(r.derived, 100, 10)), decoded(n)[100:110])
        st = r.d.derived_stats(r.derived)
        self.assertEqual(st.resumes, 1)
        self.assertGreaterEqual(st.decoded - first, 100)

    def test_a_hole_is_recorded_and_is_not_zero_bytes(self):
        r = Rig(64, params(8, hole_at=2))
        self.assertEqual(r.d.read_range(Span(r.derived, 0, 16)), decoded(64)[:16])
        self.assertEqual(r.d.read_range(Span(r.derived, 8, 16)), decoded(64)[8:16])
        self.assertEqual(r.d.read_range(Span(r.derived, 16, 8)), b"")
        self.assertEqual(r.d.read_range(Span(r.derived, 24, 8)), decoded(64)[24:32])
        holes = r.d.store.source(r.derived).holes
        self.assertEqual([(h.offset, h.length, h.error.code) for h in holes], [(16, 8, "malformed")])


if __name__ == "__main__":
    unittest.main()
