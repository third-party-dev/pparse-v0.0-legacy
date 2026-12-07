#!/usr/bin/env python3

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse


class SafetensorsIndexParsingState(pparse.State):
    """Base class of safetensors index parser states."""


class SafetensorsIndexParsingComplete(SafetensorsIndexParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


class SafetensorsIndexParsingTensors(SafetensorsIndexParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        # parser = ctx.parser()

        node._value['tensors'] = {}
        for stfname in node._value['stfiles']:
            tensors = node._value['stfiles'][stfname].value['header'].value.value
            tensor_data = node._value['stfiles'][stfname]._value['tensors']
            for tname in tensors:
                if tname == "__metadata__":
                    continue
                node._value['tensors'][tname] = {}
                node._value['tensors'][tname]['header'] = tensors[tname]
                node._value['tensors'][tname]['data'] = tensor_data[tname]

        ctx._next_state(SafetensorsIndexParsingComplete)
        return pparse.ASCEND


class SafetensorsIndexParsingShards(SafetensorsIndexParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        # parser = ctx.parser()

        from thirdparty.pparse.lazy.safetensors import configure_pparser

        from pathlib import Path

        # In a scan group the shards are handed in as members (role = weight_map file name);
        # otherwise they are opened relative to the index file.
        members = node.ctx().parser().members()
        prefix = None if members else Path(node.ctx().parser().source().data().path()).parent

        weight_map = node.value['index'].value.value['weight_map'].value
        for tname in weight_map:
            shard = weight_map[tname]
            if members:
                member = members[shard]
                data = member.data()
                st_fpath = data.path() if hasattr(data, "path") else member.name()
            else:
                st_fpath = str(prefix / shard)
            if st_fpath in node._value.get('stfiles', {}):
                # weight_map lists every tensor; open and parse each shard only once.
                continue
            if members:
                st_parser = configure_pparser()(member, "safetensors")
            else:
                st_parser = configure_pparser().from_fpath(st_fpath, parent=node)

            node._value.setdefault('stfiles', {})[st_fpath] = st_parser.new_result_root(parent=node)
            ctx.queue(node._value['stfiles'][st_fpath], required=True)

        ctx._next_state(SafetensorsIndexParsingTensors)
        return pparse.AGAIN


class SafetensorsIndexParsingIndex(SafetensorsIndexParsingState):


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        # parser = ctx.parser()

        from thirdparty.pparse.lazy.json import configure_pparser

        json_parser = configure_pparser().from_reader(node.ctx().reader(), parent=node, name="index.json")

        node._value['index'] = json_parser.new_result_root(parent=node)
        node.ctx().queue(node._value['index'], required=True)

        ctx._next_state(SafetensorsIndexParsingShards)

        return pparse.AGAIN
