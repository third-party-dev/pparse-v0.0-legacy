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

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.gguf.meta import Gguf, GgmlType

def _read_count(ctx: pparse.NodeContext, version: int) -> int:
    "Read a count/length field"
    return ctx.read_u32() if version < 2 else ctx.read_u64()

def _read_string(ctx: pparse.NodeContext, version: int) -> str:
    n = _read_count(ctx, version)
    return ctx.read_exact(n, "GGUF string data").decode("utf-8", errors="replace")

def _read_scalar(ctx: pparse.NodeContext, vtype: int):
    return ctx.unpack(Gguf.VT_STRUCT[vtype], "GGUF scalar")[0]

def _read_value(ctx: pparse.NodeContext, vtype: int, version: int):
    if vtype == Gguf.VT_STRING:
        return _read_string(ctx, version)
    if vtype == Gguf.VT_ARRAY:
        elem_type = ctx.read_u32()
        n = _read_count(ctx, version)
        return [_read_value(ctx, elem_type, version) for _ in range(n)]
    if vtype in Ggug.VT_STRUCT:
        return _read_scalar(ctx, vtype)
    raise pparse.UnsupportedFormatException(f"Unknown GGUF metadata value type: {vtype}")

# --- states ---

class GgufParsingState(pparse.State):
    """Base class of GGUF parser states."""

class GgufParsingComplete(GgufParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


class GgufParsingTensorNode(GgufParsingState):

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        node._value = ctx.read(ctx.left())
        ctx._next_state(GgufParsingComplete)
        return pparse.ASCEND

class GgufParsingTensorInfos(GgufParsingState):

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()

        # ! DevNote: LLM failed to see this header info should be a state
        version = node._value["version"]
        tensor_count = node._value["tensor_count"]

        node._value['tensor_info'] = {}
        # ! DevNote: LLM failed to see each iteration here should be a state!
        for _ in range(tensor_count):
            name = _read_string(ctx, version)
            n_dims = ctx.read_u32()
            dims = [_read_count(ctx, version) for _ in range(n_dims)]

            ggml_type = ctx.read_u32()
            offset = ctx.read_u64()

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

        # Alignment is relative to the file, which may sit inside another (a tar member, a slice).
        from thirdparty.pparse.lib.derive import source_window

        base = source_window(ctx.parser().source())[1]
        pos = ctx.tell()
        pad = (alignment - ((pos - base) % alignment)) % alignment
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
            vtype = ctx.read_u32()
            node._value['metadata'][key] = _read_value(ctx, vtype, version)
        
        ctx._next_state(GgufParsingTensorInfos)
        return pparse.AGAIN
    
class GgufParsingHeader(GgufParsingState):

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()

        magic = ctx.peek_exact(4, "GGUF magic")
        if magic != Gguf.MAGIC:
            raise pparse.UnsupportedFormatException(f"Bad GGUF magic: {magic!r}")
        ctx.skip(4)
        node._value['magic'] = magic

        version = ctx.read_u32()
        node._value['version'] = version

        node._value['tensor_count'] = _read_count(ctx, version)
        node._value['metadata_count'] = _read_count(ctx, version)

        ctx._next_state(GgufParsingMetadata)
        return pparse.AGAIN

