"""JOYY VNN models: networks, weights, graph with shapes, kernels per device."""

from __future__ import annotations

from math import isfinite, prod
from typing import Any, Dict, List

from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view import fbs
from thirdparty.pparse.view.base import View


class Vnn(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.vnnmodel"
    RESULT_KEY = "vnnmodel"
    DEFAULT_NAME = "model.vnnmodel"

    def _value(self) -> Dict[str, Any]:
        return self.root_node()._value

    def networks(self) -> List[Dict[str, Any]]:
        return self._value().get("networks", [])

    # ----- tensors -----
    def tensors(self) -> List[Dict[str, Any]]:
        """Weights of every network, named ``network/layer.part``; all are half precision."""
        return [
            dict(
                name=f"{network['name']}/{layer['name']}.{part}", type="F16", shape=tensor["shape"], elem_count=prod(tensor["shape"]),
                offset=tensor["offset"], nbytes=tensor["nbytes"], data=tensor["data"],
            )
            for network in self.networks()
            for layer in network["layers"]
            for part, tensor in layer["tensors"].items()
        ]  # fmt: skip

    def tensor_values(self, record: Dict[str, Any]) -> Any:
        import numpy

        return numpy.frombuffer(record["data"].value, "<f2").reshape(record["shape"])

    # ----- graph -----
    def graph(self, network: int = 0) -> Dict[str, Any]:
        """One network. A layer's output carries the layer's name."""
        networks = self.networks()
        if network >= len(networks):
            return dict(nodes=[], edges=[], inputs=[], outputs=[], errors=[], shapes={}, subgraphs={})
        found = networks[network]
        nodes: List[Dict[str, Any]] = []
        edges: List[Dict[str, Any]] = []
        errors: List[str] = []
        producer: Dict[str, int] = {}
        uses: Dict[str, int] = {}
        for layer in found["layers"]:
            index, name = layer["index"], layer["name"]
            for port, source in enumerate(layer["inputs"]):
                uses[source] = uses.get(source, 0) + 1
                if source in producer:
                    edges.append(dict(producer=producer[source], tensor=source, consumer=index, consumer_port=port))
                else:
                    errors.append(f"layer {name}: input {source} has no producer before it")
            if name in producer:
                errors.append(f"layer {name} is defined twice")
            producer[name] = index
            nodes.append(
                dict(
                    index=index, name=name, op_type=layer["type"][: -len("Info")], op_id=layer["code"], inputs=layer["inputs"],
                    outputs=[name], attributes=layer["attributes"], weights=list(layer["tensors"]),
                )
            )  # fmt: skip
        if len(found["layers"]) == len(found["codes"]):
            for layer in found["layers"]:
                if layer["uses"] != uses.get(layer["name"], 0):
                    errors.append(f"layer {layer['name']}: says {layer['uses']} uses, has {uses.get(layer['name'], 0)}")
            errors += [f"output {name} is not a layer" for name in found["outputs"] if name not in producer]
        shapes, macs = self._shapes(found)
        if macs and found["macs"] and len(found["layers"]) == len(found["codes"]) and macs != found["macs"]:
            errors.append(f"{macs} multiply-adds from the shapes, the file says {found['macs']}")
        return dict(
            name=found["name"], nodes=nodes, edges=edges, inputs=[item["name"] for item in found["layers"] if item["type"] == "InputInfo"],
            outputs=found["outputs"], errors=errors, shapes=shapes, macs=macs, subgraphs={},
        )  # fmt: skip

    def graphs(self) -> List[Dict[str, Any]]:
        return [self.graph(index) for index in range(len(self.networks()))]

    @staticmethod
    def _shapes(network: Dict[str, Any]) -> Any:
        """``({layer: [channels, height, width]}, multiply-adds)`` derived from the input size, as far as the rules go."""
        height, width = network["input_size"]
        if not height or not width:
            return {}, None
        shapes: Dict[str, List[int]] = {}
        macs = 0
        for layer in network["layers"]:
            kind, attributes = layer["type"], layer["attributes"]
            if kind == "InputInfo":
                first = next((item for item in network["layers"] if item["type"] == "Conv2dInfo"), None)
                if first is None:
                    return {}, None
                shapes[layer["name"]] = [first["attributes"]["in_channels"], height, width]
                continue
            sources = [shapes.get(name) for name in layer["inputs"]]
            if not sources or any(source is None for source in sources):
                return shapes, None
            channels, high, wide = sources[0]  # type: ignore[misc]
            size = [high, wide]
            weight = layer["tensors"].get("weight")
            count = prod(weight["shape"]) if weight else 0
            if "kernel" in attributes:
                kernel, stride, pads = attributes["kernel"], attributes["stride"], attributes["pads"]
                dilation = attributes.get("dilation", [1, 1])
                if not all(stride):
                    return shapes, None
                extent = [dilation[axis] * (kernel[axis] - 1) + 1 for axis in (0, 1)]
                around = [pads[axis] + pads[axis + 2] for axis in (0, 1)]
                if kind == "ConvTranspose2dInfo":
                    macs += count * high * wide
                    size = [size[axis] * stride[axis] for axis in (0, 1)]  # as the stored multiply-adds need it
                else:
                    size = [(size[axis] + around[axis] - extent[axis]) // stride[axis] + 1 for axis in (0, 1)]
                    macs += count * prod(size)
                channels = attributes.get("out_channels", channels)
            elif kind == "Upsample2dInfo":
                if not (isfinite(attributes["scale_a"]) and isfinite(attributes["scale_b"])):
                    return shapes, None
                size = [round(high * attributes["scale_a"]), round(wide * attributes["scale_b"])]
            elif kind == "ConcatenateInfo":
                channels = sum(source[0] for source in sources)  # type: ignore[index]
            elif kind == "TensorReshapeInfo":
                channels, size = channels * high * wide, [1, 1]
            elif kind == "FullConnectionInfo":
                channels, size = attributes["out_features"], [1, 1]
                macs += count
            elif kind == "PixelShuffleInfo":
                scale = attributes["scale"]
                if not (isfinite(scale) and scale > 0):
                    return shapes, None
                channels, size = round(channels / scale / scale), [round(high * scale), round(wide * scale)]
            shapes[layer["name"]] = [channels, *size]
        return shapes, macs

    # ----- kernels, provenance, file map -----
    def targets(self) -> List[Dict[str, Any]]:
        """Devices with kernels. Slot 5 holds Metal kernels, with or without a name."""
        names = self._value().get("network_names", [])
        return [dict(item, network=names[item["network"]]) for item in self._value().get("targets", []) if item["layer_count"]]

    def metadata(self) -> Dict[str, Any]:
        value = self._value()
        keep = ("name", "description", "version", "id", "part", "input_size", "macs", "device", "outputs")
        return dict(
            module=value.get("module"), versions=value.get("versions"),
            networks=[
                dict({key: network[key] for key in keep}, created="{:04}-{:02}-{:02} {:02}:{:02}:{:02}".format(*network["created"]))
                for network in self.networks()
            ],
            targets=sorted({item["name"] or f"slot {item['slot']}" for item in self.targets()}),
        )

    def regions(self) -> List[Dict[str, Any]]:
        value = self._value()
        window = SourceWindow(self._extraction)
        size = window.remaining(window.start)
        if size is None or "header_length" not in value:
            return []
        marks = [
            dict(kind="data", name=item["name"], offset=item["offset"], length=item["nbytes"], evidence="count and layer sizes")
            for item in self.tensors()
        ]
        end = value.get("end")
        if end is None:  # stopped early: what was read ends with the last layer
            end = value.get("kernel_offset", value["header_length"])
            for network in self.networks():
                last = network["layers"][-1] if network["layers"] else None
                end = max(end, last["offset"] + last["length"] if last else network["offset"] + network["header_length"])
        found: List[Dict[str, Any]] = []
        at = 0
        for mark in [*marks, dict(kind="end", offset=end, length=0)]:
            if mark["offset"] > at:
                found.append(dict(kind="structure", name="records", offset=at, length=mark["offset"] - at, evidence="typed records"))
            if mark["kind"] != "end":
                found.append(mark)
            at = mark["offset"] + mark["length"]
        if at < size:
            found.append(dict(kind="opaque", name="not read", offset=at, length=size - at, evidence="after the last record read"))
        return found

    def coverage(self) -> Dict[str, Any]:
        return fbs.coverage(self.regions())
