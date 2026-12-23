"""VNN states: file header, then per network its header and one layer per step, then one kernel entry per step."""

from __future__ import annotations

from math import prod
from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.vnnmodel import meta
from thirdparty.pparse.lib.records import RecordReader


class VnnState(pparse.State):
    """Base class of VNN parser states."""


class Complete(VnnState, pparse.CompleteState):
    """Terminal state."""


class TensorData(VnnState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        node._value = ctx.read_exact(ctx.left(), "VNN weights")
        ctx._next_state(Complete)
        return pparse.ASCEND


def _bad(message: str) -> pparse.UnsupportedFormatException:
    return pparse.UnsupportedFormatException(message)


def _expect(record: RecordReader, tag: str) -> None:
    at = record.offset
    found = record.text()
    if found != tag:
        raise _bad(f"VNN: {found[:40]!r} at offset {at} where {tag} belongs")


class Header(VnnState):
    """Magic, module name, two version numbers and the names of the networks."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        record = RecordReader(ctx, "VNN header")
        if record.take(4) != meta.MAGIC:
            raise _bad("not a VNN model: bad magic")
        module = record.text()
        versions = list(record.unpack("II"))
        _expect(record, "VNModelInfoArr")
        names = record.texts(meta.MAX_NETWORKS)
        record.commit()
        node._value.update(module=module, versions=versions, network_names=names, networks=[], targets=[], header_length=record.offset)
        ctx._next_state(Network)
        return pparse.AGAIN


class Network(VnnState):
    """One network up to its first layer: outputs, provenance, layer names and operator codes."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        root = node._value
        if len(root["networks"]) == len(root["network_names"]):
            ctx._next_state(TargetNames)
            return pparse.AGAIN
        record = RecordReader(ctx, "VNN network header")
        offset = record.offset
        _expect(record, "VNModelInfo")
        outputs = record.texts()
        _expect(record, "NetExtraInfo")
        version, model_id, part, height, width, macs = record.unpack("IIIIIQ")
        _expect(record, "TimeInfo")
        created = list(record.unpack("6I"))
        device, description = record.text(), record.text()
        names = record.texts()
        codes = list(record.unpack(f"{record.count(len(names), 2)}H"))
        if len(codes) != len(names):
            raise _bad(f"VNN network: {len(names)} layers but {len(codes)} operator codes")
        record.commit()
        root["networks"].append(
            dict(
                name=root["network_names"][len(root["networks"])], outputs=outputs, version=version, id=model_id, part=part,
                input_size=[height, width], macs=macs, created=created, device=device, description=description,
                layer_names=names, codes=codes, layers=[], offset=offset, header_length=record.offset - offset,
            )
        )
        ctx._next_state(Layer)
        return pparse.AGAIN


class Layer(VnnState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        network = node._value["networks"][-1]
        layers: List[Dict[str, Any]] = network["layers"]
        index = len(layers)
        if index == len(network["codes"]):
            ctx._next_state(Network)
            return pparse.AGAIN
        record = RecordReader(ctx, "VNN layer")
        offset = record.offset
        kind = record.text()
        code, name = record.number("H"), record.text()
        if (name, code) != (network["layer_names"][index], network["codes"][index]):
            raise _bad(f"VNN layer {index} is {name!r} with code {code}, not as the network lists it")
        inputs, uses = record.texts(), record.number("H")
        if kind not in meta.LAYERS:
            raise _bad(f"VNN layer {index}: unknown type {kind!r} at offset {offset}")
        layer = dict(index=index, type=kind, code=code, name=name, inputs=inputs, uses=uses, tensors={}, offset=offset)
        layer["attributes"] = self._attributes(record, kind)
        shapes = meta.weight_shapes(kind, layer["attributes"])
        for part, shape in shapes.items():
            count = record.count(meta.MAX_ELEMENTS, 2)
            if shape is not None and count != prod(shape):
                raise _bad(f"VNN layer {name!r}: {count} values of {part}, {prod(shape)} expected")
            layer["tensors"][part] = dict(shape=shape or [count], offset=record.skip(2 * count), nbytes=2 * count)
        record.commit()
        window = record.window
        for part in list(layer["tensors"]):
            tensor = layer["tensors"][part]
            if not tensor["nbytes"]:
                del layer["tensors"][part]
                continue
            reader = window.data.open(window.start + tensor["offset"])
            tensor["data"] = ctx.parser().new_node(node, reader=reader, length=tensor["nbytes"], state=TensorData)
        layer["length"] = record.offset - offset
        layers.append(layer)
        return pparse.AGAIN

    @staticmethod
    def _attributes(record: RecordReader, kind: str) -> Dict[str, Any]:
        if kind == "TensorReshapeInfo":
            return dict(shape=list(record.unpack(f"{record.count(16, 2)}H")))
        names, fmt = meta.LAYERS[kind]
        return meta.group(dict(zip(names, record.unpack(fmt))))


class TargetNames(VnnState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        record = RecordReader(ctx, "VNN kernel section")
        offset = record.offset
        if record.texts(meta.MAX_NETWORKS) != node._value["network_names"]:
            raise _bad(f"VNN: the kernel section at offset {offset} lists other networks")
        record.commit()
        node._value["kernel_offset"] = offset
        ctx._next_state(Target)
        return pparse.AGAIN


class Target(VnnState):
    """Eight slots per network; an unused one has no name and no layers."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        root = node._value
        targets = root["targets"]
        done = len(targets)
        if done == len(root["networks"]) * meta.SLOTS:
            root["end"] = RecordReader(ctx, "VNN end").offset
            ctx._next_state(Complete)
            return pparse.ASCEND
        network = root["networks"][done // meta.SLOTS]
        record = RecordReader(ctx, "VNN target")
        label, layers = record.text(), record.texts()
        if layers and layers != network["layer_names"]:
            raise _bad(f"VNN target {label!r} of {network['name']!r} lists other layers")
        record.commit()
        targets.append(dict(network=done // meta.SLOTS, slot=done % meta.SLOTS, name=label, layer_count=len(layers), kernels=[]))
        ctx._next_state(Kernel)
        return pparse.AGAIN


class Kernel(VnnState):
    """The implementation of one layer on one target, with the conversions before and after it."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        target = node._value["targets"][-1]
        if len(target["kernels"]) == target["layer_count"]:
            ctx._next_state(Target)
            return pparse.AGAIN
        record = RecordReader(ctx, "VNN kernel")
        summary = record.text()
        before = self._conversions(record)
        entry = dict(kernel=record.text(), quant=self._quant(record), before=before, after=self._conversions(record), summary=summary)
        record.commit()
        target["kernels"].append(entry)
        return pparse.AGAIN

    def _conversions(self, record: RecordReader) -> List[Dict[str, Any]]:
        return [dict(input=index, kernel=record.text(), quant=self._quant(record)) for index in record.texts(1 << 12)]

    @staticmethod
    def _quant(record: RecordReader) -> Optional[Dict[str, Any]]:
        """Fraction bits of the fixed-point data and, for a convolution, a second number for its weights."""
        kind = record.text()
        if not kind:
            return None
        if kind not in meta.QUANT:
            raise _bad(f"VNN: unknown kernel parameter {kind!r} at offset {record.offset}")
        return dict(type=kind, values=list(record.unpack(meta.QUANT[kind])))
