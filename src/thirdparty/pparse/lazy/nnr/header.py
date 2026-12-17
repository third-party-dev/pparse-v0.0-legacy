"""Unit headers. Each function fills ``unit`` as it reads, so a failure keeps the fields before it.

A function raises ``Opaque`` for syntax that is not applied (no sample backs it, or it is not known).
"""

from __future__ import annotations

import struct

from . import meta
from .bits import BitReader, Invalid


class Opaque(Exception):
    """The rest of the unit is left unparsed, for the reason given."""


def unit_start(bits: BitReader, unit: dict) -> None:
    long_form = bits.u(1)
    unit["length"] = bits.u(31 if long_form else 15)
    kind = bits.u(6)
    unit["type"] = kind
    unit["type_name"] = meta.UNIT_TYPES.get(kind, f"type {kind}")
    unit["independently_decodable"] = bits.u(1)
    unit["partial_data_counter"] = None
    if bits.u(1):
        unit["partial_data_counter"] = bits.u(8)


def start_unit(bits: BitReader, unit: dict, stream: dict) -> None:
    unit["profile"] = bits.u(8)


def parameter_set(bits: BitReader, unit: dict, stream: dict) -> None:
    names = ("topology_carriage", "sparsification", "pruning", "unification", "decomposition_performance_map")
    unit["flags"] = [name for name in names if bits.u(1)]
    unit["quantization_method_flags"] = bits.u(3)
    unit["topology_indexed_reference"] = bits.u(1)
    if stream["profile"] == 0:
        bits.u(7)  # reserved
    else:
        has_base, has_performance, has_metric_map, unit["parent_signalling"] = [bits.u(1) for _ in range(4)]
        bits.u(3)  # nnr_pre_flag or a reserved bit, then 2 reserved
        if has_base:
            unit["base_model_id"] = bits.string()
        if has_performance or has_metric_map:
            unit["performance_metric_type"] = bits.string()
    if unit["quantization_method_flags"] & 3:
        unit["qp_density"] = bits.u(3)
        unit["quantization_parameter"] = bits.i(13)
    if unit["flags"] not in ([], ["topology_carriage"]):
        raise Opaque("performance maps are not parsed")
    if stream["profile"] == 1 and has_performance:
        unit["validation_set_performance"] = struct.unpack("<f", bits.u(32).to_bytes(4, "big"))[0]
    bits.align()


def topology(bits: BitReader, unit: dict, stream: dict) -> None:
    unit["storage_format"] = bits.u(8)
    unit["storage_format_name"] = meta.TPL_STORAGE.get(unit["storage_format"], "unknown")
    unit["compression_format"] = bits.u(8)
    if unit["storage_format"] == meta.TPL_REFLIST and not unit["compression_format"]:
        count = bits.count(bits.ue(7) + 2, meta.MAX_NAMES, 8, "name")
        bits.align()
        unit["names"] = [bits.string() for _ in range(count)]


def data_unit(bits: BitReader, unit: dict, stream: dict) -> None:
    payload_type = bits.u(5)
    if payload_type not in meta.PAYLOAD_TYPES:
        raise Opaque(f"unknown payload type {payload_type}")
    unit["payload_type"] = payload_type
    unit["payload_type_name"] = meta.PAYLOAD_TYPES[payload_type]
    multiple, has_format, has_parameters = bits.u(1), bits.u(1), bits.u(1)

    if stream["indexed_reference"]:
        raise Opaque("indexed tensor names are not parsed")
    if multiple:
        count = bits.count(bits.ue(7) + 2, meta.MAX_NAMES, 8, "name")
        bits.align()
        unit["names"] = [bits.string() for _ in range(count)]
    else:
        unit["names"] = [bits.string()]

    if stream["profile"] == 1:
        node_identifiers(bits, unit, stream)

    if payload_type in (meta.PT_FLOAT, meta.PT_BLOCK) and bits.u(1):
        unit["codebook"] = codebook(bits)
    if payload_type != meta.PT_RAW_FLOAT:
        unit["dependent_quantization"] = bits.u(1)
    if has_format:
        unit["decompressed_data_format"] = bits.u(7)

    if not has_parameters:
        raise Opaque("no input parameters: tensor dimensions are not in the unit")
    has_dimensions, has_unary_length = bits.u(1), bits.u(1)
    unit["compressed_parameter_types"] = cpt = bits.u(4)
    if cpt & meta.CPT_DC:
        raise Opaque("decomposed tensors are not parsed")
    if has_dimensions:
        count = bits.count(bits.ue(1), meta.MAX_DIMS, 8, "dimension")
        unit["dims"] = dims = [bits.ue(7) for _ in range(count)]
    elif stream.get("dims") is not None:  # an update: the caller gives the shape of the first name
        unit["dims"] = dims = list(stream["dims"])
    else:
        raise Opaque(meta.NO_DIMENSIONS)
    if multiple and payload_type != meta.PT_BLOCK:
        raise Opaque("several names outside a BLOCK unit are not parsed")
    if has_unary_length:
        unit["cabac_unary_length_minus1"] = bits.u(8)
    if len(dims) > 1:
        if stream["profile"] == 1:
            unit["first_tensor_dimension_shift"] = bits.ue(1)
        unit["scan_order"] = order = bits.u(4)
        if order:
            unit["entry_points"] = entry_points(bits, dims[0], order, unit.get("dependent_quantization", 0))
    bits.align()


def node_identifiers(bits: BitReader, unit: dict, stream: dict) -> None:
    """The profile 1 fields that place a data unit in a tree of incremental updates."""
    has_node = bits.u(1)
    if has_node:
        unit["device_id"], unit["parameter_id"], unit["put_node_depth"] = bits.ue(1), bits.ue(5), bits.ue(4)
    if not stream["parent_signalling"] or not bits.u(1):
        return
    kind = bits.u(2)
    unit["parent"] = parent = {"type": kind, "temporal_context": bits.u(1)}
    if kind == 0:
        parent["device_id"] = bits.ue(1)
        if not has_node:
            unit["parameter_id"], unit["put_node_depth"] = bits.ue(5), bits.ue(4)
    elif kind in (1, 2):
        length = 32 if kind == 1 else 64
        parent["payload_hash"] = f"{bits.u(8 * length):0{2 * length}x}"
    else:
        raise Invalid(f"unknown parent node id type {kind}")


def codebook(bits: BitReader) -> dict:
    egk = bits.u(4)
    size = bits.count(bits.ue(2), meta.MAX_CODEBOOK, 1, "codebook entry")
    zero = (size >> 1) + bits.ie(2)
    if not 0 <= zero < size:
        raise Invalid("codebook zero offset is outside the codebook")
    values = [0] * size
    values[zero] = previous = bits.ie(7)
    for j in range(zero - 1, -1, -1):
        previous -= bits.ue(egk) + 1
        values[j] = previous
    previous = values[zero]
    for j in range(zero + 1, size):
        previous += bits.ue(egk) + 1
        values[j] = previous
    return {"egk": egk, "zero_offset": zero, "values": values}


def entry_points(bits: BitReader, rows: int, order: int, dependent: int) -> list:
    """``[value, dq_state, bits]`` for every block row but the first; ``bits`` is the length of the row before it."""
    side = 4 << order
    count = max(0, ((rows + side - 1) >> (2 + order)) - 1)
    bits.count(count, meta.MAX_ENTRY_POINTS, 8, "entry point")
    out, length = [], 0
    for j in range(count):
        value = bits.u(8)
        state = bits.u(3) if dependent else 0
        length = bits.ue(11) if j == 0 else length + bits.ie(7)
        out.append([value, state, length])
    return out


PARSERS = {meta.STR: start_unit, meta.MPS: parameter_set, meta.TPL: topology, meta.NDU: data_unit}
