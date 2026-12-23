"""Derived sources: a codec plugin run as steps over an input span (spec/step-contract.md "Codecs";
host-semantics rules 28 and 29), the Python twin of ``pparse-core``'s ``driver/derive.rs``.

Decoding is lazy. A read decodes until the output covers the end of the range, and the part behind the
read offset is dropped when it exceeds ``Config.derived_keep``. A read behind the window resumes from the
checkpoint with the greatest output offset at or before it (or from the start).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Optional, Tuple

from . import cbor, msg
from .cbor import CborError, NodeRef, Span
from .store import Checkpoint, Derivation, Hole, StoreError, StoredError

Extent = Span


@dataclass
class DerivedEnd:
    length: int
    consumed: Optional[int]  # None if the codec did not finish cleanly
    error: Optional[Tuple[str, str]] = None


@dataclass
class DerivedStats:
    decoded: int = 0  # output bytes produced by every pass together
    resumes: int = 0  # restarts behind the window
    steps: int = 0


class _DerivedRun:
    def __init__(self, owner, codec, version, fixed_digest, params, source_input: Extent):
        self.owner: NodeRef = owner
        self.codec = codec
        self.version = version
        self.fixed = fixed_digest
        self.params = params
        self.input = source_input
        self.state: Any = None
        self.in_off = source_input.offset
        self.cache_start = 0
        self.cache = bytearray()
        self.out_pos = 0
        self.inbox: list = []
        self.pass_done = False
        self.end: Optional[DerivedEnd] = None
        self.stats = DerivedStats()


class DeriveMixin:
    """Mixed into ``Driver``; needs ``store``, ``plugins``, ``sources``, ``config``, ``_call``,
    ``_window_cls`` and ``_derived`` (a dict set up by ``Driver.__init__``)."""

    def _derive_create(self, node: NodeRef, codec: str, params: Any, inputs: list):
        """The id of the derived source for a derive request (made or found), or an error message."""
        if len(inputs) != 1:
            return None, "a codec takes exactly one input span"
        inp = Extent(inputs[0].source, inputs[0].offset, inputs[0].length)
        version = self.plugins.version(codec)
        if version is None:
            return None, "unknown codec"
        try:
            parent = self.store.source(inp.source)
        except StoreError:
            return None, "unknown input source"
        whole = parent.end[0] == "final" and parent.end[1] == inp.length and inp.offset == 0
        unipath = parent.unipath
        if not whole:
            unipath += f"#dat+slice:/?offset={inp.offset}&length={inp.length}"
        name = codec
        if isinstance(params, cbor.PairMap):
            name = next((v for k, v in params.pairs if k == "name" and isinstance(v, str)), codec)
        unipath += f"#dat+{name}:/"
        penc = cbor.encode(params)
        for s in self.store.sources.values():
            d = s.derivation
            if s.kind == "derived" and d is not None and d.codec == codec and cbor.encode(d.params) == penc and list(d.inputs) == [inp]:
                return s.id, None
        digest = self.store.fixed_put(params)
        sid = self.store.source_add(unipath, "derived", ("unknown",))
        self.store.source_set_derivation(sid, Derivation(codec, params, [inp]))
        self._derived[sid] = _DerivedRun(node, codec, version, digest, params, inp)
        return sid, None

    def derived_stats(self, source: int) -> Optional[DerivedStats]:
        r = self._derived.get(source)
        return r.stats if r is not None else None

    def derived_end(self, source: int) -> Optional[DerivedEnd]:
        r = self._derived.get(source)
        return r.end if r is not None else None

    def derived_finish(self, source: int) -> Optional[DerivedEnd]:
        """Decode a derived source to its end if it has not been, and say how it ended."""
        self._derived_fill(source, 0, 1 << 64)
        return self.derived_end(source)

    def read_range(self, r: Extent) -> bytes:
        """Bytes of a range of any source, derived ones decoded on demand. Short at the end of the source
        and at a hole; empty inside a hole."""
        run = self._derived.get(r.source)
        if run is None:
            return bytes(self.sources.read_up_to(r))
        want = self._derived_available(r)
        if want == 0 or r.offset < run.cache_start:
            return b""
        i = r.offset - run.cache_start
        return bytes(run.cache[i : i + want])

    def _derived_available(self, r: Extent) -> int:
        self._derived_fill(r.source, r.offset, r.offset + r.length)
        run = self._derived.get(r.source)
        if run is None:
            return 0
        have = min(max(run.out_pos - r.offset, 0), r.length)
        if r.offset < run.cache_start:
            have = 0
        try:
            holes = self.store.source(r.source).holes
        except StoreError:
            holes = []
        for h in holes:
            if h.offset <= r.offset < h.offset + h.length:
                return 0
            if h.offset > r.offset:
                have = min(have, h.offset - r.offset)
        return have

    def _derived_fill(self, source: int, offset: int, upto: int) -> None:
        run = self._derived.get(source)
        if run is None:
            return
        if offset < run.cache_start:
            self._derived_restart(source, run, offset)
        idle = 0
        while not run.pass_done and run.out_pos < upto:
            before = run.out_pos
            self._derived_step(source, run)
            idle = idle + 1 if run.out_pos == before else 0
            if idle > 100_000:
                self._derived_finish_pass(source, run, None, ("internal", "codec makes no progress"))
            self._derived_trim(run, offset)
        self._derived_trim(run, offset)

    def _derived_trim(self, run: _DerivedRun, offset: int) -> None:
        keep = self.config.derived_keep
        if len(run.cache) > keep and run.cache_start < offset:
            drop = min(len(run.cache) - keep, offset - run.cache_start)
            del run.cache[:drop]
            run.cache_start += drop

    def _derived_restart(self, source: int, run: _DerivedRun, offset: int) -> None:
        cps = [c for c in self.store.source(source).checkpoints if c.output_offset <= offset]
        if cps:
            c = max(cps, key=lambda c: c.output_offset)
            run.state = cbor.decode(c.state)
            run.in_off = c.input_offset
            run.out_pos = c.output_offset
            run.cache_start = c.output_offset
        else:
            run.state = None
            run.in_off = run.input.offset
            run.out_pos = 0
            run.cache_start = 0
        run.cache = bytearray()
        run.inbox = []
        run.pass_done = False
        run.stats.resumes += 1

    def _derived_finish_pass(self, source: int, run: _DerivedRun, consumed: Optional[int], error) -> None:
        run.pass_done = True
        if run.end is None:
            run.end = DerivedEnd(run.out_pos, consumed, error)
            self.store.source_set_end(source, ("final", run.out_pos))

    def _derived_step(self, source: int, run: _DerivedRun) -> None:
        budget = self.config.budget
        input_end = run.input.offset + run.input.length
        span = Extent(run.input.source, run.in_off, max(input_end - run.in_off, 0))
        try:
            ends = [msg.SourceEnd(span.source, self._msg_end_of(self.store.source(span.source).end))]
        except StoreError:
            ends = [msg.SourceEnd(span.source, msg.Unknown())]
        key = (run.codec, run.version, run.fixed)
        try:
            out_bytes, _ = self._call(key, run.owner, span, run.fixed, run.params, run.state, run.inbox, ends, budget)
        except Exception:
            return self._derived_finish_pass(source, run, None, ("internal", "codec trapped"))
        run.inbox = []
        run.stats.steps += 1
        try:
            out = msg.decode_output(out_bytes, self.config.limits)
        except CborError:
            return self._derived_finish_pass(source, run, None, ("internal", "malformed codec output"))
        if out.live:
            # A codec's state is what its checkpoints are made of: it is always in the output.
            return self._derived_finish_pass(source, run, None, ("internal", "codec output is live"))
        for op in out.ops:
            if isinstance(op, msg.EmitOp):
                run.cache += op.data
                run.out_pos += len(op.data)
                run.stats.decoded += len(op.data)
                if op.checkpoint is not None:
                    row = self.store.source(source)
                    if not any(c.output_offset == run.out_pos for c in row.checkpoints):
                        self.store.source_add_checkpoint(source, Checkpoint(op.checkpoint.input_offset, run.out_pos, cbor.encode(op.checkpoint.state)))
            elif isinstance(op, msg.HoleOp):
                row = self.store.source(source)
                if not any(h.offset == run.out_pos for h in row.holes):
                    self.store.source_add_hole(source, Hole(run.out_pos, op.length, StoredError(op.error.code, op.error.message)))
                zeros = min(op.length, 1 << 26)
                run.cache += bytes(zeros)
                run.out_pos += zeros
            else:
                return self._derived_finish_pass(source, run, None, ("internal", "a codec may only emit and hole"))
        run.state = out.state
        served = False
        room = budget.bytes
        for req in out.requests:
            if isinstance(req, msg.BytesReq):
                for r in req.ranges:
                    end = min(input_end, r.offset + r.length)
                    want = Extent(r.source, r.offset, min(max(end - r.offset, 0), room))
                    data = self.read_range(want)
                    room = max(room - len(data), 0)
                    run.inbox.append(self._window_cls(req.id, Extent(r.source, r.offset, r.length), data))
                    served = True
        st = out.status
        if isinstance(st, msg.Again):
            pass
        elif isinstance(st, msg.Wait):
            if not served:
                self._derived_finish_pass(source, run, None, ("internal", "codec waits without a request"))
        elif isinstance(st, msg.Done):
            self._derived_finish_pass(source, run, run.in_off - run.input.offset + st.consumed, None)
        else:
            self._derived_finish_pass(source, run, None, (st.error.code, st.error.message))
