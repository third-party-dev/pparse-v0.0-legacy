"""MPEG NNR view: units, tensor names and shapes, quantization fields and regions (docs/formats/FORMAT-nnr.md).

Tensor values load on demand: DeepCABAC payloads go through the ``nnr-deepcabac`` codec (one data
unit at a time) and RAW_FLOAT payloads are plain float32.

An edition 2 incremental update leaves out what the receiver already has. ``use_shapes`` gives the tensor
shapes of the model; ``use_earlier`` gives the earlier update streams, for units whose contexts depend on them.
"""

from __future__ import annotations

import math
from array import array
from typing import Mapping, Optional, Sequence

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.nnr import MODULE, header, meta
from thirdparty.pparse.lazy.nnr.bits import BitReader, Invalid, OutOfBits
from thirdparty.pparse.lib import codecs
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View


CODING_RULES = ((0, 32), (1, 32), (1, 31))
PROFILE_1_RULES = ((1, 31),)  # the edition 2 implementations (INCTM 2.0, nncodec2) agree

# Header fields that every chunk of one partial data unit repeats.
_PER_CHUNK = ("index", "offset", "length", "partial_data_counter")


def block_order(cpt: int) -> list[int]:
    """Indices into a BLOCK unit's name list, in coded order: LS, BI, the batch norm four, weight.

    The names are stored as weight, LS, batch norm (beta, gamma, mean, var), BI (NNCodec
    ``__get_topology_elem_id_order``); decomposed (DC) units are not parsed.
    """
    ls, bn, bi = bool(cpt & meta.CPT_LS), bool(cpt & meta.CPT_BN), bool(cpt & meta.CPT_BI)
    order = [1] if ls else []
    if bi:
        order.append(1 + ls + 4 * bn)
    if bn:
        order.extend(range(1 + ls, 5 + ls))
    return order + [0]


def _matrix(shape: list) -> list:
    """``[rows, columns]``: the first dimension by the rest, as the coder sees a tensor."""
    return [shape[0], math.prod(shape[1:])] if shape else [1, 1]


class NNR(View):
    PARSER_MODULE = MODULE
    RESULT_KEY = "nnr"
    DEFAULT_NAME = "unnamed.nnc"

    def _value(self) -> dict:
        return self.root_node().value

    @property
    def profile(self) -> Optional[int]:
        return self._value()["profile"]

    def units(self) -> list[dict]:
        return self._value()["units"]

    def pending(self) -> Optional[dict]:
        """The unit the file stops in, with the header fields read so far."""
        return self._value()["pending"]

    def problems(self) -> list[str]:
        return self._value()["problems"]

    def parameters(self) -> Optional[dict]:
        """The model parameter set (quantization method, ``qp_density``, ``quantization_parameter``)."""
        return next((u for u in self.units() if u["type"] == meta.MPS), None)

    def _data_units(self, view: "NNR") -> list:
        """``data_units`` of ``view``, with the shapes given to this view."""
        if view is self:
            return self.data_units()
        saved = getattr(view, "_shapes_by_name", {})
        view._shapes_by_name = getattr(self, "_shapes_by_name", {})
        try:
            return view.data_units()
        finally:
            view._shapes_by_name = saved

    def _updates(self, unit: dict, device: Optional[int]) -> dict:
        """``{depth: (view, unit)}`` of the given data units below ``unit`` in the tree of updates that
        code its parameter. ``device`` picks one where the streams of several devices have it.

        Writers do not give devices distinct identifiers reliably, so the identifier only breaks ties:
        which streams form the chain is the caller's choice.
        """
        depth = unit.get("put_node_depth")
        if depth is None or "parameter_id" not in unit:
            raise pparse.UnsupportedFormatException("the unit does not say where it is in the tree of updates")
        if depth > meta.MAX_CHAIN:
            raise pparse.UnsupportedFormatException(f"more than {meta.MAX_CHAIN} earlier updates")
        found: dict[int, list] = {}
        for view in [self, *getattr(self, "_earlier", [])]:
            for other, _, _ in self._data_units(view):
                if other.get("parameter_id") == unit["parameter_id"] and other.get("put_node_depth", depth) < depth:
                    found.setdefault(other["put_node_depth"], []).append((view, other))
        out = {}
        for level, entries in found.items():
            same = [e for e in entries if e[1].get("device_id") == device]
            entries = entries if len(entries) == 1 else same
            if len(entries) != 1:
                raise pparse.UnsupportedFormatException(
                    "several earlier updates have this tensor; give use_earlier the streams of one chain"
                )
            out[level] = entries[0]
        return out

    def _previous(self, view: "NNR", unit: dict) -> tuple:
        """The update one level below ``unit``: ``(view, unit index)``."""
        device = unit["parent"].get("device_id", unit.get("device_id"))
        found = self._updates(unit, device).get(unit.get("put_node_depth", 0) - 1)
        if found is None:
            raise pparse.UnsupportedFormatException(
                "the contexts depend on the previous update of this tensor, which is not given (see use_earlier)"
            )
        return found[0], found[1]["index"]

    def _levels_of(self, view: "NNR", index: int) -> dict:
        cache = self.__dict__.setdefault("_levels", {})
        if (view, index) not in cache:
            cache[(view, index)] = self._decode(view, index, levels=True)
        return cache[(view, index)]

    def _history(self, view: "NNR", unit: dict, names: list) -> list:
        """One byte per element of each tensor: non-zero where any earlier update changed it."""
        earlier = self._updates(unit, unit.get("device_id"))
        # A tensor may be left out of an update, so completeness is judged over all tensors.
        depths = {
            other.get("put_node_depth")
            for v in [self, *getattr(self, "_earlier", [])]
            for other, _, _ in self._data_units(v)
        }
        if not depths.issuperset(range(1, unit["put_node_depth"])):
            raise pparse.UnsupportedFormatException(
                "history dependent contexts need every earlier update (see use_earlier)"
            )
        out = [None] * len(names)
        for _, (v, other) in sorted(earlier.items()):
            levels = self._levels_of(v, other["index"])
            for i, name in enumerate(names):
                changed = bytes(map(bool, array("i", levels.get(name, b""))))
                before = out[i] or bytes(len(changed))
                if len(before) != len(changed):
                    raise pparse.UnsupportedFormatException("an earlier update has another shape")
                out[i] = bytes(a | b for a, b in zip(before, changed))
        return out

    def use_shapes(self, shapes: Mapping[str, Sequence[int]]) -> None:
        """Shapes of the model's tensors by name, for data units that leave out their dimensions.

        A wrong shape usually shows as a decoding error, but not always.
        """
        checked = {}
        for name, shape in shapes.items():
            dims = [int(d) for d in shape]
            if len(dims) > meta.MAX_DIMS or any(d < 0 for d in dims):
                raise ValueError(f"not a tensor shape: {name} {shape}")
            checked[name] = dims
        self._shapes_by_name, self._decoded, self._levels = checked, None, {}

    def use_earlier(self, views: Sequence["NNR"]) -> None:
        """The update streams that this one builds on (``put_node_depth`` below its own), in any order.

        Give the streams of one chain: for one device the earlier updates it was coded against, which in a
        federated run may be the server's. A wrong chain usually fails to decode, but not always. The
        given streams take their shapes from this view.
        """
        self._earlier, self._decoded, self._levels = list(views), None, {}

    def _resolve(self, view: "NNR", unit: dict) -> dict:
        """``unit`` of ``view`` with its header finished from a shape given to ``use_shapes``."""
        if unit.get("opaque_reason") != meta.NO_DIMENSIONS:
            return unit
        names = unit.get("names")
        dims = names and getattr(self, "_shapes_by_name", {}).get(names[0])
        if dims is None:
            return unit
        # Every lookup of a tensor walks every unit, so a finished header is kept.
        cache, key = view.__dict__.setdefault("_resolved", {}), (unit["index"], tuple(dims))
        if key not in cache:
            cache[key] = self._finish_header(view, unit, dims)
        return cache[key]

    @staticmethod
    def _finish_header(view: "NNR", unit: dict, dims: list) -> dict:
        data = view.read_range(unit["offset"], min(unit["length"], meta.MAX_HEADER))
        bits, full = BitReader(data), {"index": unit["index"], "offset": unit["offset"]}
        value = view._value()
        stream = {key: value[key] for key in ("profile", "indexed_reference", "parent_signalling")}
        try:
            header.unit_start(bits, full)
            header.data_unit(bits, full, {**stream, "dims": dims})
        except (header.Opaque, Invalid, OutOfBits) as e:
            return {**unit, "opaque_reason": str(e) or f"the header does not fit the shape {dims}"}
        full.update(header_length=(bits.pos + 7) // 8, shape_given=True)
        return full

    def data_units(self) -> list[tuple[dict, list[dict], Optional[str]]]:
        """``(header, units, problem)`` of every data unit. A unit split into partial data units is one
        entry: ``units`` are its chunks in order, and ``problem`` says why they do not join. The stream
        does not give the number of chunks, so a lost first chunk shows only when the values are decoded."""
        out, units, at = [], [self._resolve(self, u) for u in self.units()], 0
        while at < len(units):
            first = units[at]
            at += 1
            if first["type"] != meta.NDU:
                continue
            count = first["partial_data_counter"]
            if count is None:
                out.append((first, [first], None))
                continue
            chunks = [first]
            header = {k: v for k, v in first.items() if k not in _PER_CHUNK}
            # Every later chunk of the same header with a lower counter belongs to this unit, so that a
            # gap leaves one broken unit and not a second, shorter one.
            while at < len(units) and 0 < (units[at]["partial_data_counter"] or 0) < chunks[-1]["partial_data_counter"]:
                if {k: v for k, v in units[at].items() if k not in _PER_CHUNK} != header:
                    break
                chunks.append(units[at])
                at += 1
            problem = None
            if first["independently_decodable"]:
                problem = "independently decodable partial data units are not joined"
            elif [c["partial_data_counter"] for c in chunks] != list(range(count, 0, -1)):
                problem = f"partial data unit: {len(chunks)} of {count} chunks present"
            out.append((first, chunks, problem))
        return out

    def tensors(self) -> list[dict]:
        """Tensors named by the data units. ``shape`` is ``None`` where the stream does not give it.

        ``data`` holds ``offset`` and ``length`` of the payload, or ``pieces`` (a list of those) when it
        is split over partial data units. ``update`` is set on a profile 1 tensor that codes a change
        to a parent node's values rather than the values.
        """
        out = []
        for unit, chunks, problem in self.data_units():
            names = unit.get("names")
            if not names:
                continue
            dtype = "I32" if unit["payload_type"] == meta.PT_INT else "F32"
            data = None  # an unparsed header or a missing chunk hides the payload
            reason = unit.get("opaque_reason") or problem
            if reason is None:
                pieces = [self._payload(chunk) for chunk in chunks]
                data = pieces[0] if len(pieces) == 1 else {"pieces": pieces}
            for name, shape in zip(names, self._shapes(unit)):
                count = None if shape is None else math.prod(shape)
                raw = bool(data) and unit["payload_type"] == meta.PT_RAW_FLOAT and (
                    sum(p["length"] for p in data.get("pieces", [data])) == (count or 0) * 4
                )
                out.append({
                    "name": name, "type": dtype, "shape": shape, "elem_count": count,
                    "nbytes": None if count is None else count * 4, "unit": unit["index"],
                    "data": data and {"kind": "raw_float32" if raw else "deepcabac", **data},
                    **({} if reason is None else {"reason": reason}),
                    **({"update": True} if "parent" in unit else {}),
                })
        return out

    @staticmethod
    def _payload(unit: dict) -> dict:
        head = unit["header_length"]
        return {"offset": unit["offset"] + head, "length": unit["length"] - head}

    def _read_payload(self, data: dict) -> bytes:
        return b"".join(self.read_range(p["offset"], p["length"]) for p in data.get("pieces", [data]))

    @staticmethod
    def _shapes(unit: dict) -> list:
        """The shape of every name of a data unit. A BLOCK unit stores the main tensor's; the others
        are vectors of its first dimension."""
        names, dims = unit["names"], unit.get("dims")
        if dims is None:
            return [None] * len(names)
        if len(names) == 1:
            return [dims]
        cpt = unit.get("compressed_parameter_types", 0)
        if not dims or len(block_order(cpt)) != len(names):
            return [dims] + [None] * (len(names) - 1)
        return [dims] + [[dims[0]] for _ in names[1:]]

    def tensor_names(self) -> list[str]:
        return [t["name"] for t in self.tensors()]

    def tensor(self, name: str) -> dict:
        for t in self.tensors():
            if t["name"] == name:
                return t
        raise KeyError(name)

    def get_data_bytes(self, name: str) -> bytes:
        """The values of one tensor, little-endian (``type``: I32 or F32). Decodes its whole data unit.

        Raises:
            UnsupportedFormatException: The values cannot be decoded (the message says why).
            EndOfDataException: The file is cut short.
        """
        tensor = self.tensor(name)
        if tensor["data"] is None:
            raise pparse.UnsupportedFormatException(f"{name}: {tensor['reason']}")
        if tensor["data"]["kind"] == "raw_float32":
            return self._read_payload(tensor["data"])
        return self.unit_values(tensor["unit"])[name]

    def unit_values(self, index: int) -> dict[str, bytes]:
        """``{name: values}`` of every tensor of data unit ``index`` (the first chunk's index for a split
        unit). The last unit decoded is kept."""
        cached = getattr(self, "_decoded", None)
        if cached and cached[0] == index:
            return cached[1]
        out = self._decode(self, index, levels=False)
        self._decoded = (index, out)
        return out

    def _decode(self, view: "NNR", index: int, levels: bool) -> dict[str, bytes]:
        """The values (or int32 levels) of data unit ``index`` of ``view``: this view or an earlier one."""
        unit, chunks, problem = next(
            (entry for entry in self._data_units(view) if entry[0]["index"] == index),
            (view.units()[index], [], "not the start of a data unit"),
        )
        if unit["type"] != meta.NDU or "opaque_reason" in unit or problem:
            raise pparse.UnsupportedFormatException(unit.get("opaque_reason") or problem or "not a data unit")
        if unit.get("first_tensor_dimension_shift"):
            raise pparse.UnsupportedFormatException("a first tensor dimension shift is not applied")
        if unit["payload_type"] == meta.PT_RAW_FLOAT:
            raise pparse.UnsupportedFormatException("RAW_FLOAT payload does not match the tensor size")
        names, shapes = unit["names"], self._shapes(unit)
        if any(shape is None for shape in shapes):
            raise pparse.UnsupportedFormatException("a tensor shape is not known")
        order = block_order(unit.get("compressed_parameter_types", 0)) if len(names) > 1 else [0]
        quantized = unit["payload_type"] != meta.PT_INT
        mps = view.parameters() or {}
        if quantized and (any(u["type"] == meta.LPS for u in view.units()) or "quantization_parameter" not in mps):
            raise pparse.UnsupportedFormatException("no usable quantization parameters")
        if "cabac_unary_length_minus1" not in unit:
            raise pparse.UnsupportedFormatException("the unit does not store the number of greater-than flags")

        sizes = [math.prod(shapes[i]) for i in order]
        book = unit.get("codebook")
        payload = b"".join(view._read_payload(self._payload(chunk)) for chunk in chunks)
        params = {
            "tensors": [_matrix(shapes[i]) for i in order],
            "quantized": quantized,
            "dependent": unit.get("dependent_quantization", 0),
            "scan_order": unit.get("scan_order", 0),
            "qp_density": mps.get("qp_density"),
            "quantization_parameter": mps.get("quantization_parameter"),
            "codebook": book and book["values"],
            "codebook_zero": book and book["zero_offset"],
            "profile": view.profile,
            "parent": int("parent" in unit),
            "levels": levels,
        }
        if unit.get("parent", {}).get("temporal_context"):
            earlier = self._levels_of(*self._previous(view, unit))
            params["below"] = [earlier.get(names[i]) for i in order]
            if any(entry is None for entry in params["below"]):
                raise pparse.UnsupportedFormatException("the earlier update does not code the same tensors")
        # Profile 0 writers differ and the stream does not say which wrote it, so each rule is tried until one ends on
        # the terminating bin at the last byte. ``(greater-than flags - stored value, prefix_shifts)``:
        # NNCodec; ISO test model NCTM 6.21; ISO test model INCTM 2.0 writing profile 0.
        failure = None
        def attempt(extra: int, prefix_shifts: int, **more: list) -> bytes:
            return codecs.codec("nnr-deepcabac").decompress(payload, {
                **params, **more, "unary_flags": unit["cabac_unary_length_minus1"] + extra,
                "prefix_shifts": prefix_shifts,
            })

        for rule in PROFILE_1_RULES if view.profile else CODING_RULES:
            try:
                values = attempt(*rule)
                break
            except pparse.UnsupportedFormatException as e:
                failure = failure or e
        else:
            # Only the payload says whether it needs the history, and reading it takes every earlier update.
            if not (view.profile and "parent" in unit and unit.get("put_node_depth", 0) > 1):
                raise failure
            values = attempt(*PROFILE_1_RULES[0], history=self._history(view, unit, [names[i] for i in order]))
        out, at = {}, 0
        for i, size in zip(order, sizes):
            out[names[i]] = values[at : at + 4 * size]
            at += 4 * size
        return out

    def read_range(self, offset: int, length: int) -> bytes:
        window = SourceWindow(self._extraction)
        data = window.read(window.start + offset, length)
        if len(data) != length:
            raise pparse.EndOfDataException(f"data {offset}+{length} is cut short")
        return data

    def regions(self) -> list[dict]:
        """Every byte of the parsed units, and of an unframed suffix."""
        out = []

        def add(kind: str, name: str, offset: int, length: int, evidence: str) -> None:
            if length > 0:
                out.append({"kind": kind, "name": name, "offset": offset, "length": length, "evidence": evidence})

        for unit in self.units():
            label = f"{unit['type_name']}[{unit['index']}]"
            head = unit["header_length"]
            add("structure", f"{label} header", unit["offset"], head, "unit syntax")
            why = unit.get("opaque_reason") or ("DeepCABAC payload" if unit["type"] == meta.NDU else "unit data")
            add("opaque", f"{label} payload", unit["offset"] + head, unit["length"] - head, why)
        suffix = self._value()["opaque_suffix"]
        if suffix:
            add("opaque", "unframed bytes", suffix["offset"], suffix["length"], suffix["reason"])
        return out

    def coverage(self) -> dict:
        by_kind: dict[str, int] = {}
        for r in self.regions():
            by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + r["length"]
        total = sum(by_kind.values())
        return {"total": total, "by_kind": by_kind, "fraction": 1.0 if total else 0.0}

    def metadata(self) -> dict:
        mps = self.parameters() or {}
        return {
            "profile": self.profile,
            "qp_density": mps.get("qp_density"),
            "quantization_parameter": mps.get("quantization_parameter"),
            "topology": [u.get("storage_format_name") for u in self.units() if u["type"] == meta.TPL],
        }
