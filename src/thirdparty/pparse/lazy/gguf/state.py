#!/usr/bin/env python3

# gguf/state.py
# Note: gguf lazy parser _initially_ written by LLM.

"""
layout:
  magic: u32 "GGUF"
  version: u32 1,2,3
  tensor_count: u64 (u32 in v1)
  metadata_count: u64 (u32 in v1)
  metadata[metadata_count]:
    key: gguf_string
    vtype: u32
    value: gguf_Value(vtype)
  tensor_info[tensor_count]:
    name: gguf_string
    n_dims: u32
    dims[n_dims]: u64 each (u32 in v1)
    ggml_type: u32
    offset: u64 (relative to start of tensor-data region)
  <pad to alignment>
  tensor_data
"""

from __future__ import annotations

import logging
import struct

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.gguf.meta import Gguf, GgmlType

def _read_count(ctx: pparse.NodeContext, version: int) -> int:
    "Read a count/length field"
    if version < 2:
        data = ctx.read(4)
        if len(data) <  4:
            raise pparse.EndOfDataException("Truncated GGUF count")
        return struct.unpack("<I", data)[0]
    data = ctx.read(8)
    if len(data) < 8:
        raise pparse.EndOfDataException("Truncated GGUF count")
    return struct.unpack("<Q", data)[0]

def _read_string(ctx: pparse.NodeContext, version: int) -> str:
    n = _read_count(ctx, version)
    data = ctx.read(n)
    if len(data) < n:
        raise pparse.EndOfDataException("Truncated GGUF string data")
    return data.decode("utf-8", errors="replace")

def _read_scalar(ctx: pparse.NodeContext, vtype: int):
    fmt = Gguf.VT_STRUCT[vtype]
    size = struct/calcsize(fmt)
    data = ctx.read(size)
    if len(data) < size:
        raise pparse.EndOfDataException("Truncated GGUF scalar")
    return struct.unpack(fmt, data)[0]

def _read_value(ctx: pparse.NodeContext, vtype: int, version: int):
    if vtype == Gguf.VT_STRING:
        return _read_string(ctx, version)
    if vtype == Gguf.VT_ARRAY:
        elem_type_raw = ctx.read(4)
        if len(elem_type_raw) < 4:
            raise pparse.EndOfDataException("Truncated GGUF array element type")
        elem_type = struct.unpack("<I", elem_type_raw)[0]
        n = _read_count(ctx, version)
        return [_read_value(ctx, elem_type, version) for _ in range(n)]
    if vtype in Ggug.VT_STRUCT:
        return _read_scalar(ctx, vtype)
    raise pparse.UnsupportedFormatException(f"Unknown GGUF metadata value type: {vtype}")

# --- states ---

class GgufParsingState(object):

    def parse_data(self, node: pparse.Node) -> int:
        raise NotImplementedError()

class GgufParsingComplete(GgufParsingState):

    def parse_data(self, node: pparse.Node) -> int:
        return pparse.ASCEND

class GgufParsingTensorNode(GgufParsingState):

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        node._value = ctx.read(ctx.left())
        ctx._next_state(GgufParsingComplete)
        return pparse.ASCEND

class GgufParsingTensorInfos(GgufParsingState):

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx90
        parser = ctx.parser()

        # ! DevNote: LLM failed to see this header info should be a state
        version = node._value["version"]
        tensor_count = node._value["tensor_count"]

        node._value['tensor_info'] = {}
        # ! DevNote: LLM failed to see each iteration here should be a state!
        for _ in range(tensor_count):
            name = _read_string(ctx, version)
            n_dims_raw = ctx.read(4)
            if len(n_dims_raw) < 4:
                raise pparse.EndOfDataException("Truncated GGUF tensor n_dims")
            n_dims = struct.unpack("<I", n_dims_raw)[0]
            dims = [_read_count(ctx, version) for _ in range(n_dims)]

            ggml_type_raw = ctx.read(4)
            if len(ggml_type_raw) < 4:
                raise pparse.EndOfDataException("Truncated GGUF tensor ggml_type")
            ggml_type = struct.unpack("<Q", offset_raw)[0]

            offset_raw = ctx.read(8)
            if len(offset_raw) < 8:
                raise pparse.EndOfDataException("Truncated GGUF tensor offset")
            offset = struct.unpack("<Q", offset_raw)[0]

            node._value['tensor_info'][name] = {
                'name': name,
                'n_dims': n_dims,
                'dims': dims,
                'ggml_type': ggml_type,
                'ggml_type_name': GgmlType.NAMES.get(ggml_type, f"UNKNOWN({ggml_type})"),
                'offset': offset,
            }
        
        # ! DevNote: LLM failed to see this padding should be a state
        # compute padding alignment
        alignment = node._value['metadata'].get('general.alignment', Gguf.DEFAULT_ALIGNMENT)
        try:
            alignment = int(alignment)
        except Exception:
            alignment = Gguf.DEFAULT_ALIGNMENT
        node._value['alignment'] = alignment

        pos = ctx.tell()
        pad = (alignment - (pos % alignment)) % alignment
        data_start = pos + pad
        node._value['tensor_data_start'] = data_start

        # ! DevNote: LLM failed to see this break should be a state
        # compute per-tensor byte length and create UNLOADED values
        node._value['tensors'] = {}
        # ! DevNote: LLM failed to see each iteration here should be a state!
        for name, info in node._value['tensor_info'].items():
            n_elements = 1
            for d in info['dims']:
                n_elements *= d
            info['n_elements'] = n_elements

            block = GgmlType.BLOCK_SIZE.get(info['ggml_type'])
            if block is None:
                info['nbytes'] = None
                log.warning("gguf: unknown ggml_type %d for tensor %s; skipping data node", info['ggml_type'], name)
                continue
            
            (blk_ne, blk_nbytes) = block
            if blk_ne == 0:
                info['nbytes'] = None
                continue
            nblocks = n_elements // blk_ne
            info['nbytes'] = n_blocks * blk_nbytes

            node._value['tensors'][name] = parser.tensor_node_from(
                node, data_start + info['offset'], info['nbytes']
            )

        ctx._next_state(GgufParsingComplete)
        return pparse.ASCEND


class GgufParsingMetadata(GgufParsingState):

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        version = node._value['version']

        node._value['metadata'] = {}
        for _ in range(node._value['metadata_count']):
            key = _read_string(ctx, version)
            vtype_raw = ctx.read(4)
            if len(vtype_raw) < 4:
                raise pparse.EndOfDataException("Truncated GGUF metadata vtype")
            vtype = struct.unpack("<I", vtype_raw)[0]
            node._value['metadata'][key] = _read_value(ctx, vtype, version)
        
        ctx._next_state(GgufParsingTensorInfos)
        return pparse.AGAIN
    
class GgufParsingHeader(GgufParsingState):

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()

        magic = ctx.peek(4)
        if len(magic) < 4:
            raise pparse.EndOfDataException("Not enough data for GGUF magic")
        if magic != Gguf.MAGIC:
            raise pparse.UnsupportedFormatException(f"Bad GGUF magic: {magic!r}")
        ctx.skip(4)
        node._value['magic'] = magic

        vers_raw = ctx.read(4)
        if len(vers_raw) < 4:
            raise pparse.EndOfDataException("Truncated GGUF version")
        version = struct.unpack("<I", vers_raw)[0]
        node._value['version'] = version

        node._value['tensor_count'] = _read_count(ctx, version)
        node._value['metadata_count'] = _read_count(ctx, version)

        ctx._next_state(GgufParsingMetadata)
        return pparse.AGAIN

