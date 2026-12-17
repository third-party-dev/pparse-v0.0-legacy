"""MPEG NNR streams: identification, unit headers, tensor names and shapes, hostile and truncated input.

Layout and evidence: docs/formats/FORMAT-nnr.md. The streams in tests/data/nnr were generated with NNCodec from
random weights (tests/labs/nnc/mpeg/gen.py); their oracles are NNCodec's own decode. Those in tests/data/nnr/edition2
are profile 1 streams from nncodec2 (gen_edition2.py there), with its decode as the oracle.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from test_scan import probe_all

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.nnr import meta
from thirdparty.pparse.lib import Rank, codecs
from thirdparty.pparse.view.nnr import NNR

DATA = Path(__file__).resolve().parent.parent / "data"
STREAMS = sorted((DATA / "nnr").glob("*.nnc"))
EDITION2 = sorted((DATA / "nnr" / "edition2").glob("*.nnc"))
# NDU header lengths, FORMAT-nnr.md "Test vectors".
HEADERS = {"small": [19, 15], "small_nodq": [19, 15], "mixed": [24, 18, 20, 14], "mixed_codebook": [99, 38, 128, 14], "mixed_scan1": [24, 18, 30, 14], "block": [47], "block_bn": [79]}


def view(data: bytes, name: str = "m.nnc") -> NNR:
    return NNR().from_bytesio(io.BytesIO(data), fname=name)


def assert_tiles(v: NNR, size: int) -> None:
    cursor = 0
    for region in v.regions():
        assert region["offset"] == cursor and region["length"] > 0
        cursor += region["length"]
    assert cursor == size


# ----- a writer for the syntax no generated stream uses -----


class Bits:
    def __init__(self) -> None:
        self.bits: list[int] = []

    def u(self, n: int, value: int) -> "Bits":
        self.bits += [(value >> i) & 1 for i in range(n - 1, -1, -1)]
        return self

    def ue(self, k: int, value: int) -> "Bits":
        while value >= 1 << k:
            self.u(1, 0)
            value -= 1 << k
            k += 1
        return self.u(1, 1).u(k, value)

    def align(self) -> "Bits":
        self.u(1, 1)
        return self.u(-len(self.bits) % 8, 0)

    def string(self, text: str) -> "Bits":
        for byte in text.encode() + b"\0":
            self.u(8, byte)
        return self

    def bytes(self) -> bytes:
        bits = self.bits + [0] * (-len(self.bits) % 8)
        return bytes(int("".join(map(str, bits[i : i + 8])), 2) for i in range(0, len(bits), 8))


def unit(kind: int, body: bytes = b"", counter: int | None = None) -> bytes:
    head = bytes([kind << 2 | (2 if counter is None else 1)]) + (b"" if counter is None else bytes([counter]))
    size = 2 + len(head) + len(body)
    if size < meta.LONG_SIZE_MIN:
        return struct.pack(">H", size) + head + body
    return struct.pack(">I", 0x80000000 | size + 2) + head + body


def stream(*units: bytes, profile: int = 0) -> bytes:
    mps = Bits().u(5, 0).u(3, 1).u(1, 0).u(7, 0).u(3, 2).u(13, 0).align().bytes()
    return unit(meta.STR, bytes([profile])) + unit(meta.MPS, mps) + b"".join(units)


def ndu(name: str, dims: list[int], payload: bytes, payload_type: int = meta.PT_RAW_FLOAT) -> bytes:
    bits = Bits().u(5, payload_type).u(1, 0).u(1, 0).u(1, 1).string(name)
    if payload_type != meta.PT_RAW_FLOAT:
        bits.u(1, 0) if payload_type == meta.PT_FLOAT else None  # codebook_present
        bits.u(1, 0)  # dq_flag
    bits.u(1, 1).u(1, 0).u(4, 0).ue(1, len(dims))
    for dim in dims:
        bits.ue(7, dim)
    if len(dims) > 1:
        bits.u(4, 0)
    return unit(meta.NDU, bits.align().bytes() + payload)


# ----- identification -----


@pytest.mark.parametrize("path", STREAMS, ids=lambda p: p.stem)
def test_probe(path: Path) -> None:
    data = path.read_bytes()
    for name in ("m.nnc", "m.nctm"):
        ranks = probe_all(name, data)
        assert [k for k, rank in ranks.items() if rank == Rank.STRUCTURE] == ["nnr"]
    assert probe_all("m.bin", data) == {"nnr": Rank.MAGIC}


def test_probe_weak_signals() -> None:
    start = b"\x00\x04\x02\x00"
    assert probe_all("m.nnc", start)["nnr"] == Rank.EXTENSION
    assert "nnr" not in probe_all("m.bin", start)
    assert "nnr" not in probe_all("m.bin", start * 8)
    assert "nnr" not in probe_all("m.bin", b"\x00\x04\x02\x07" + stream(unit(meta.TPL, b"\0\0"))[4:])
    assert probe_all("m.bin", stream(unit(meta.TPL, b"\0\0"), profile=1)) == {"nnr": Rank.MAGIC}


def test_no_other_fixture_matches() -> None:
    for path in DATA.rglob("*"):
        if not path.is_file() or "nnr" in path.relative_to(DATA).parts:
            continue
        with path.open("rb") as handle:
            head = handle.read(1 << 16)
        assert "nnr" not in probe_all(path.name, head), path


# ----- layout and tensors -----


@pytest.mark.parametrize("path", STREAMS, ids=lambda p: p.stem)
def test_streams(path: Path) -> None:
    data = path.read_bytes()
    oracle = json.loads(path.with_suffix(".oracle.json").read_text())
    v = view(data)
    assert v.errors == [] and v.problems() == [] and v.pending() is None and v.profile == 0
    assert [u["header_length"] for u in v.units() if u["type"] == meta.NDU] == HEADERS[path.stem]
    assert all("opaque_reason" not in u for u in v.units())
    assert set(oracle) <= set(v.tensor_names())
    for t in v.tensors():
        if t["shape"] is not None and t["name"] in oracle:
            assert t["shape"] == oracle[t["name"]]["shape"]
        assert t["data"]["kind"] == "deepcabac"
    if not path.stem.startswith("block"):
        assert {t["name"]: t["shape"] for t in v.tensors()} == {k: o["shape"] for k, o in oracle.items()}
    assert_tiles(v, len(data))
    assert v.metadata()["qp_density"] is not None


def test_block_tensors_are_named_and_shaped() -> None:
    v = view((DATA / "nnr" / "block.nnc").read_bytes())
    assert [(t["name"], t["shape"]) for t in v.tensors()] == [
        ("c.weight", [16, 8, 3, 3]), ("c.weight_scaling", [16]), ("c.bias", [16]),
    ]


def test_codebook_and_entry_points() -> None:
    books = [u["codebook"] for u in view((DATA / "nnr" / "mixed_codebook.nnc").read_bytes()).units() if "codebook" in u]
    assert books and all(b["values"] == sorted(set(b["values"])) for b in books)
    v = view((DATA / "nnr" / "mixed_scan1.nnc").read_bytes())
    rows = [u for u in v.units() if u.get("entry_points")]
    assert rows
    for u in rows:
        assert sum(e[2] for e in u["entry_points"]) < 8 * (u["length"] - u["header_length"])


def test_raw_float_and_int_units() -> None:
    values = struct.pack("<6f", *range(6))
    data = stream(ndu("a", [2, 3], values), ndu("steps", [1], b"\x12", meta.PT_INT))
    v = view(data)
    assert v.errors == [] and v.problems() == []
    a, steps = v.tensors()
    assert (a["type"], a["shape"], a["data"]["kind"]) == ("F32", [2, 3], "raw_float32")
    assert v.read_range(a["data"]["offset"], a["data"]["length"]) == values
    assert (steps["type"], steps["data"]["kind"]) == ("I32", "deepcabac")
    assert_tiles(v, len(data))


def test_long_size_form() -> None:
    values = bytes(4 * 9000)
    data = stream(ndu("big", [9000], values), ndu("after", [1], bytes(4)))
    v = view(data)
    assert v.errors == [] and v.problems() == [] and v.tensor_names() == ["big", "after"]
    assert v.tensor("big")["data"]["length"] == len(values)
    assert probe_all("m.nnc", data[: 1 << 16])["nnr"] == Rank.STRUCTURE
    assert_tiles(v, len(data))


def test_reference_list_topology() -> None:
    body = bytes([meta.TPL_REFLIST, 0]) + Bits().ue(7, 0).align().string("a").string("b").bytes()
    tpl = view(stream(unit(meta.TPL, body))).units()[2]
    assert tpl["names"] == ["a", "b"] and tpl["header_length"] == tpl["length"]


@pytest.mark.parametrize(
    "data, reason",
    [
        (stream(unit(meta.LPS, b"\x00\x00")), "LPS units are not parsed"),
        (stream(unit(40, b"\x00")), "type 40 units"),
    ],
    ids=["lps", "unknown-type"],
)
def test_units_without_evidence_stay_opaque(data: bytes, reason: str) -> None:
    v = view(data)
    assert v.errors == []
    assert reason in v.units()[-1]["opaque_reason"]
    assert_tiles(v, len(data))


def test_nested_file_parses_like_a_top_level_one() -> None:
    data = (DATA / "nnr" / "mixed_scan1.nnc").read_bytes()
    outer = pparse.BytesExtraction(
        name="outer.bin", reader=pparse.BytesIoData(io.BytesIO(b"J" * 13 + data + b"T" * 40)).open()
    )
    inner = pparse.BytesExtraction.child_of(outer, "inner.nnc", pparse.Range(outer.data().open(13), len(data)))
    nested = NNR(extraction=inner)
    pparse.default_registry().parser(NNR.PARSER_MODULE)()(inner, "nnr").new_result_root().load()
    assert nested.units() == view(data).units() and nested.tensors() == view(data).tensors()


# ----- tensor values (DeepCABAC) -----


@pytest.mark.parametrize("path", STREAMS, ids=lambda p: p.stem)
def test_values_match_nncodec(path: Path) -> None:
    """Uniform and codebook quantization, dependent quantization on and off, INT, scan order 1 and a BLOCK unit."""
    oracle = json.loads(path.with_suffix(".oracle.json").read_text())
    v = view(path.read_bytes())
    for name, expected in oracle.items():
        kind = "<i4" if v.tensor(name)["type"] == "I32" else "<f4"
        values = np.frombuffer(v.get_data_bytes(name), kind).reshape(v.tensor(name)["shape"])
        if path.stem == "block" and name == "c.weight":
            # NNCodec returns the weight already multiplied by weight_scaling; pparse keeps both as stored.
            scaling = np.frombuffer(v.get_data_bytes("c.weight_scaling"), "<f4")
            values = values * scaling.reshape(-1, 1, 1, 1)
        # Codebook values come back as float64 from NNCodec.
        got = np.ascontiguousarray(values.astype(expected["dtype"])).tobytes()
        assert hashlib.sha256(got).hexdigest() == expected["sha256"], name


def test_coding_rules_are_tried_in_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Writers disagree on the number of greater-than flags (checked on the ISO streams, which are not in the repo)."""
    codec = codecs.codec("nnr-deepcabac")
    seen = []

    def fake(raw: bytes, params: dict) -> bytes:
        seen.append((params["unary_flags"], params["prefix_shifts"]))
        if len(seen) < 3:
            raise pparse.UnsupportedFormatException(f"rule {len(seen)}")
        return bytes(4 * sum(rows * columns for rows, columns in params["tensors"]))

    monkeypatch.setattr(codec, "decompress", fake)
    v = view((DATA / "nnr" / "small.nnc").read_bytes())
    assert v.get_data_bytes("a.bias") == bytes(16)
    assert seen == [(10, 32), (11, 32), (11, 31)]


def _params(**changes: object) -> dict:
    return {
        "tensors": [[4, 3]], "quantized": True, "unary_flags": 10, "dependent": 1, "scan_order": 0,
        "qp_density": 2, "quantization_parameter": -32, **changes,
    }


@pytest.mark.parametrize(
    "payload, params",
    [
        (b"", _params()),
        (bytes(2), None),
        (bytes(64), _params()),
        (b"\xff" * 64, _params()),
        (bytes(8), _params(tensors=[[1 << 20, 1 << 20]])),
        (bytes(8), _params(tensors=[[-1, 4]])),
        (bytes(8), _params(unary_flags=10**9)),
        (bytes(8), _params(prefix_shifts=7)),
        (b"\x12\x34", _params(tensors=[[1000, 1000]])),
        (b"\x12\x34", _params(tensors=[[0, 5]], scan_order=1)),
    ],
    ids=["empty", "no-params", "zeros", "ones", "too-many", "negative", "flags", "shifts", "short", "no-rows"],
)
def test_bad_payloads_are_refused(payload: bytes, params: dict | None) -> None:
    with pytest.raises(pparse.UnsupportedFormatException):
        codecs.codec("nnr-deepcabac").decompress(payload, params)


@pytest.mark.parametrize(
    "name", ["mixed_codebook", "edition2/codebook", "edition2/sparse_cb", "edition2/rowskip_scan1"]
)
def test_damaged_payloads_never_escape(name: str) -> None:
    data = (DATA / "nnr" / f"{name}.nnc").read_bytes()
    units = [u for u in view(data).units() if u["type"] == meta.NDU]
    for unit in units:
        start, end = unit["offset"] + unit["header_length"], unit["offset"] + unit["length"]
        for at in range(start, end, max(1, (end - start) // 12)):
            v = view(data[:at] + bytes([data[at] ^ 0x5A]) + data[at + 1 :])
            try:
                v.unit_values(unit["index"])
            except pparse.UnsupportedFormatException:
                pass


def test_values_that_cannot_be_decoded_say_why() -> None:
    v = view(stream(unit(meta.NDU, b"\xf8\x00")))
    assert v.tensors() == []
    with pytest.raises(pparse.UnsupportedFormatException, match="unknown payload type"):
        v.unit_values(2)
    v = view(stream(ndu("a", [3], bytes(4))))
    with pytest.raises(pparse.UnsupportedFormatException, match="does not match"):
        v.get_data_bytes("a")


def test_batch_norm_block_order() -> None:
    """The names of a BLOCK unit are weight, beta, gamma, mean, var, bias (values: test_values_match_nncodec)."""
    v = view((DATA / "nnr" / "block_bn.nnc").read_bytes())
    assert v.tensor_names() == ["c.weight", "bn.bias", "bn.weight", "bn.running_mean", "bn.running_var", "c.bias"]


# ----- profile 1 (edition 2) -----


def assert_matches_oracle(v: NNR, path: Path) -> None:
    for name, expected in json.loads(path.with_suffix(".oracle.json").read_text()).items():
        tensor = v.tensor(name)
        values = np.frombuffer(v.get_data_bytes(name), "<i4" if tensor["type"] == "I32" else "<f4")
        got = np.ascontiguousarray(values.reshape(tensor["shape"]).astype(expected["dtype"])).tobytes()
        assert hashlib.sha256(got).hexdigest() == expected["sha256"], name


@pytest.mark.parametrize("path", EDITION2, ids=lambda p: p.stem)
def test_profile_1_values_match_nncodec2(path: Path) -> None:
    """Uniform and codebook quantization, row skipping, scan order 1, a BLOCK unit and parent signalling."""
    data = path.read_bytes()
    v = view(data)
    assert v.errors == [] and v.problems() == [] and v.profile == 1
    assert all("opaque_reason" not in u for u in v.units())
    assert_tiles(v, len(data))
    assert_matches_oracle(v, path)
    assert probe_all("m.nnc", data)["nnr"] == Rank.STRUCTURE


def _profile_1_stream(node: Bits) -> bytes:
    """A profile 1 stream with parent signalling and one INT unit whose node fields are ``node``."""
    mps = Bits().u(5, 0).u(3, 1).u(1, 0).u(1, 0).u(1, 0).u(1, 0).u(1, 1).u(3, 0).u(3, 2).u(13, 0).align().bytes()
    body = Bits().u(5, meta.PT_INT).u(1, 0).u(1, 0).u(1, 1).string("a")
    body.bits += node.bits
    body.u(1, 0).u(1, 1).u(1, 0).u(4, 0).ue(1, 1).ue(7, 4).align()
    return unit(meta.STR, b"\x01") + unit(meta.MPS, mps) + unit(meta.NDU, body.bytes() + bytes(4))


@pytest.mark.parametrize("temporal", [0, 1])
def test_profile_1_updates_of_a_parent(temporal: int) -> None:
    node = Bits().u(1, 1).ue(1, 0).ue(5, 3).ue(4, 2).u(1, 1).u(2, 1).u(1, temporal).u(256, 0xABCD)
    v = view(_profile_1_stream(node))
    found = v.units()[-1]
    assert (found["device_id"], found["parameter_id"], found["put_node_depth"]) == (0, 3, 2)
    assert found["parent"] == {"type": 1, "temporal_context": temporal, "payload_hash": "0" * 60 + "abcd"}
    assert v.tensor("a")["update"] is True and v.tensor("a")["shape"] == [4]
    if temporal:
        with pytest.raises(pparse.UnsupportedFormatException, match="greater-than flags"):
            v.get_data_bytes("a")


def test_shapes_from_the_caller_finish_an_update_without_dimensions() -> None:
    values = struct.pack("<6f", *range(6))
    header = Bits().u(5, meta.PT_RAW_FLOAT).u(1, 0).u(1, 0).u(1, 1).string("w").u(1, 0)
    header.u(1, 0).u(1, 0).u(4, 0)  # no dimensions, no unary length, no block types
    header.ue(1, 0).u(4, 0)  # what follows the two dimensions: first dimension shift, scan order
    mps = Bits().u(5, 0).u(3, 1).u(1, 0).u(7, 0).u(3, 2).ue(7, 0).bytes()
    data = stream(unit(meta.MPS, mps), unit(meta.NDU, header.align().bytes() + values), profile=1)
    v = view(data)
    assert v.tensor("w")["shape"] is None and "dimensions" in v.tensor("w")["reason"]
    v.use_shapes({"w": (2, 3)})
    assert v.tensor("w")["shape"] == [2, 3] and v.get_data_bytes("w") == values
    with pytest.raises(ValueError):
        v.use_shapes({"w": (-1,)})


def _chain(case: str) -> list:
    return [view((DATA / "nnr" / "updates" / f"{case}_{n}.nnc").read_bytes()) for n in (1, 2, 3)]


@pytest.mark.parametrize("case", ["tca", "hdsp", "tca_hdsp"])
def test_update_chain_matches_nncodec2(case: str) -> None:
    views = _chain(case)
    for n, v in enumerate(views, 1):
        v.use_earlier(views[: n - 1][::-1])
        oracle = json.loads((DATA / "nnr" / "updates" / f"{case}_{n}.oracle.json").read_text())
        for name, expected in oracle.items():
            assert hashlib.sha256(v.get_data_bytes(name)).hexdigest() == expected["sha256"], (n, name)


@pytest.mark.parametrize("case", ["tca", "hdsp", "tca_hdsp"])
def test_update_without_its_earlier_streams_is_refused(case: str) -> None:
    first, second, third = _chain(case)
    for given in ([], [first]):  # the third update needs the second
        third.use_earlier(given)
        with pytest.raises(pparse.UnsupportedFormatException, match="use_earlier"):
            third.get_data_bytes("a.weight")
    third.use_earlier([first, second, _chain(case)[1]])
    with pytest.raises(pparse.UnsupportedFormatException):
        third.get_data_bytes("a.weight")  # two candidates for one level


# ----- partial data units -----


def split(path: Path, chunks: int) -> list[bytes]:
    """The units of ``path`` with every data unit cut into ``chunks`` partial data units."""
    data, out = path.read_bytes(), []
    for u in view(data).units():
        whole = data[u["offset"] : u["offset"] + u["length"]]
        if u["type"] != meta.NDU:
            out.append(whole)
            continue
        header, payload = whole[3 : u["header_length"]], whole[u["header_length"] :]
        step = -(-len(payload) // chunks)
        out += [unit(meta.NDU, header + payload[i * step : (i + 1) * step], counter=chunks - i) for i in range(chunks)]
    return out


@pytest.mark.parametrize("chunks", [1, 3])
def test_partial_data_units_are_joined(chunks: int) -> None:
    path = DATA / "nnr" / "mixed_scan1.nnc"
    data = b"".join(split(path, chunks))
    v = view(data)
    assert v.errors == [] and v.problems() == []
    assert v.tensor_names() == view(path.read_bytes()).tensor_names()
    pieces = v.tensor("conv.weight")["data"].get("pieces")
    assert (pieces is None) if chunks == 1 else (len(pieces) == chunks)
    assert_tiles(v, len(data))
    for name, expected in json.loads(path.with_suffix(".oracle.json").read_text()).items():
        kind = "<i4" if v.tensor(name)["type"] == "I32" else "<f4"
        assert hashlib.sha256(v.get_data_bytes(name)).hexdigest() == expected["sha256"], (name, kind)


@pytest.mark.parametrize("drop", [1, 2], ids=["middle", "last"])
def test_missing_chunk_keeps_names_without_values(drop: int) -> None:
    units = split(DATA / "nnr" / "small.nnc", 3)
    del units[-3 + drop]  # a chunk of the last tensor
    v = view(b"".join(units))
    assert v.tensor_names() == view((DATA / "nnr" / "small.nnc").read_bytes()).tensor_names()
    (broken,) = [t for t in v.tensors() if t["data"] is None]
    assert broken["name"] == "a.bias" and "2 of 3 chunks" in broken["reason"]
    with pytest.raises(pparse.UnsupportedFormatException, match="chunks"):
        v.get_data_bytes("a.bias")
    assert v.get_data_bytes("a.weight")


def test_missing_first_chunk_fails_to_decode() -> None:
    """The counter then starts at 2 and looks whole; only the arithmetic decoder can tell."""
    units = split(DATA / "nnr" / "small.nnc", 3)
    del units[-3]
    with pytest.raises(pparse.UnsupportedFormatException):
        view(b"".join(units)).get_data_bytes("a.bias")


def test_independently_decodable_chunks_are_not_joined() -> None:
    body = bytes([meta.NDU << 2 | 3, 1]) + ndu("a", [1], bytes(4))[3:]
    v = view(stream(struct.pack(">H", 2 + len(body)) + body))
    assert "independently decodable" in v.tensor("a")["reason"]


def test_parameter_set_cut_between_the_quantization_fields() -> None:
    mps = Bits().u(5, 0).u(3, 1).u(1, 0).u(7, 0).u(3, 2).bytes()  # qp_density, no quantization_parameter
    data = unit(meta.STR, b"\0") + unit(meta.MPS, mps[:3]) + ndu("a", [3], b"\x12\x34", meta.PT_FLOAT)
    v = view(data)
    assert v.units()[1]["qp_density"] == 2 and "quantization_parameter" not in v.units()[1]
    with pytest.raises(pparse.UnsupportedFormatException, match="quantization parameters"):
        v.get_data_bytes("a")


# ----- truncated and hostile input -----


def test_every_truncation_keeps_the_units_before_it() -> None:
    data = (DATA / "nnr" / "small.nnc").read_bytes()
    full = view(data).units()
    ends = [u["offset"] + u["length"] for u in full]
    for cut in range(4, len(data)):
        v = view(data[:cut])
        assert v.units() == full[: sum(end <= cut for end in ends)], cut


def test_truncated_payload_shows_its_header() -> None:
    data = (DATA / "nnr" / "small.nnc").read_bytes()
    v = view(data[:-1])
    assert v.pending()["names"] and v.pending()["index"] == len(v.units())


HOSTILE = {
    "unit size 0": stream(b"\x00\x00\x16\x00"),
    "unit past the end": stream(struct.pack(">I", 0xFFFFFFFF) + bytes([meta.NDU << 2 | 2]) + bytes(8)),
    # RAW_FLOAT with input parameters: tensor_dimensions_flag, unary flag, cpt, then the dimension count.
    "huge dimension count": stream(unit(meta.NDU, Bits().u(8, 0x11).string("a").u(6, 0x20).ue(1, 2**31).bytes())),
    "too many dimensions": stream(unit(meta.NDU, Bits().u(8, 0x11).string("a").u(6, 0x20).ue(1, 999).bytes())),
    "unterminated name": stream(unit(meta.NDU, b"\x11" + b"a" * 64)),
    "endless zero prefix": stream(unit(meta.NDU, b"\x11a\0\x80" + bytes(64))),
    "huge codebook": stream(unit(meta.NDU, Bits().u(8, 0x09).string("a").u(1, 1).u(4, 0).ue(2, 2**30).bytes())),
    "huge name count": stream(unit(meta.NDU, Bits().u(8, 0x0D).ue(7, 2**30).align().bytes())),
}


@pytest.mark.parametrize("name", sorted(HOSTILE))
def test_hostile(name: str) -> None:
    data = HOSTILE[name]
    v = view(data)
    assert len(v.units()) in (2, 3)
    if name == "unit past the end":
        assert [type(e) for e in v.errors] == [pparse.EndOfDataException] and v.pending() is not None
    else:
        assert v.errors == [] and v.problems()
        assert_tiles(v, len(data))


def test_not_a_stream() -> None:
    for data in (b"NNC3" + bytes(64), b"\x00\x04\x02\x09" + bytes(64), b"\x00\x04\x02"):
        v = view(data)
        assert v.errors
