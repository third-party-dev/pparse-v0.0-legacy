"""KModel: layers and weights (V3, V4) or modules, functions and sections (V5 to V7).

nncase containers carry no tensor names: values are named ``<memory>:<address>``. StackVM bytecode (V5+) and
K210/K230 kernel sections are reported as regions, not decoded.
"""

from __future__ import annotations

import struct
from typing import Any, Dict, List, Optional

from thirdparty.pparse.lazy.kmodel import meta
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View

_WIDTH = {"F32": 4, "U8": 1, "I8": 1, "I32": 4}
MAX_BODY = 1 << 28


def _f32(word: int) -> float:
    return struct.unpack("<f", word.to_bytes(4, "little"))[0]


def _i32(word: int) -> int:
    return word - (1 << 32) if word >= 1 << 31 else word


class _Words:
    """u32 words of one layer body, read in order; ``None`` past the end."""

    def __init__(self, data: bytes) -> None:
        self.data, self.at = data, 0

    def take(self, count: int = 1) -> Optional[list]:
        if self.at + 4 * count > len(self.data):
            self.at = len(self.data) + 1
            return None
        found = list(struct.unpack_from(f"<{count}I", self.data, self.at))
        self.at += 4 * count
        return found


class KModel(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.kmodel"
    RESULT_KEY = "kmodel"
    DEFAULT_NAME = "unnamed.kmodel"

    def _value(self) -> Dict[str, Any]:
        return self.root_node().value

    def _read(self, offset: int, length: int) -> bytes:
        window = SourceWindow(self._extraction)
        return window.read(window.start + offset, min(length, MAX_BODY))

    def metadata(self) -> Dict[str, Any]:
        value = self._value()
        found = dict(version=value.get("version"), **value.get("header", {}))
        if found.get("version") == 4:
            found["target"] = meta.TARGETS[found["target"]]
        if "layers" in value:
            found["layers"] = len(value["layers"])
        if "modules" in value:
            found["modules"] = [
                dict(
                    kind=m["kind"], version=m["version"], length=m["length"], functions=len(m["functions"]),
                    mempools={meta.V5_MEMORY.get(p["location"], p["location"]): p["size"] for p in m["mempools"]},
                )
                for m in value["modules"]
            ]
        return found

    def regions(self) -> List[Dict[str, Any]]:
        value = self._value()
        window = SourceWindow(self._extraction)
        found = []
        if value.get("constants"):
            found.append(dict(kind="opaque", name="constants", evidence="header size field", **value["constants"]))
        for number, module in enumerate(value.get("modules", [])):
            for section in module["sections"]:
                why = "StackVM bytecode" if module["kind"] == "stackvm" else f"{module['kind']} payload"
                found.append(
                    dict(
                        kind="opaque", name=f"module{number}{section['name']}", offset=section["offset"],
                        length=section["length"], evidence=f"section table; {why} not decoded",
                    )
                )
        for region in value.get("regions", []):
            region = dict(region)
            if region["length"] is None:
                region["length"] = window.remaining(window.start + region["offset"])
            found.append(region)
        return found

    # -- layers (V3, V4) ---------------------------------------------------

    def _tensor(self, name: str, dtype: str, shape: list, offset: int, layer: int) -> Dict[str, Any]:
        count = 1
        for dim in shape:
            count *= dim
        nbytes = count * _WIDTH[dtype]
        data = self._read(offset, nbytes) if 0 <= nbytes <= MAX_BODY else b""
        record = dict(name=name, type=dtype, shape=shape, offset=offset, nbytes=nbytes, layer=layer, data=data)
        if len(data) != nbytes:
            record.update(data=None, nbytes=None)
        return record

    def _layers(self):
        """Every V3/V4 layer as ``(node, tensors)``."""
        value = self._value()
        decode = {3: self._v3_layer, 4: self._v4_layer}.get(value.get("version"))
        for index, entry in enumerate(value.get("layers", []) if decode else []):
            node = dict(index=index, name=f"layer{index}", inputs=[], outputs=[], attributes={})
            tensors: list = []
            decode(entry, node, tensors)
            yield node, tensors

    def _v3_layer(self, entry: dict, node: dict, tensors: list) -> None:
        kind, index = entry["type"], node["index"]
        node["op_type"] = meta.V3_LAYERS.get(kind, f"type_{kind}")
        body = self._read(entry["offset"], entry["length"])
        words = _Words(body)
        head = words.take()
        if head is None:
            return
        node["attributes"]["flags"] = head[0]
        if kind == 10240:
            return self._v3_conv(entry, words, node, tensors)
        if kind in (16, 17):
            fields = words.take(2)
            if fields and fields[1] <= 1024:
                node["outputs"] = [f"main:{fields[0]}"]
                for _ in range(fields[1]):
                    pair = words.take(2)
                    if pair:
                        node["inputs"].append(f"main:{pair[0]}")
            return
        if kind not in meta.V3_FIELDS:
            return
        pair = words.take(2)
        if pair is None:
            return
        node["inputs"] = [f"main:{pair[0]}"]
        node["outputs"] = [f"{'kpu' if kind in (10241, 10243) else 'main'}:{pair[1]}"]
        for field in meta.V3_FIELDS[kind]:
            name, _, count = field.partition("*")
            found = words.take(int(count or 1))
            if found is None:
                return
            if name.startswith("f:"):
                node["attributes"][name[2:]] = _f32(found[0])
            else:
                node["attributes"][name] = found if count else found[0]
        if kind == 18:
            rows, cols = node["attributes"]["in_channels"], node["attributes"]["out_channels"]
            at = entry["offset"] + words.at
            for name, shape in (("weights", [rows, cols]), ("bias", [cols])):
                record = self._tensor(f"layer{index}.{name}", "F32", shape, at, index)
                tensors.append(record)
                node["inputs"].append(record["name"])
                at += record["nbytes"] or 0

    def _v3_conv(self, entry: dict, words: _Words, node: dict, tensors: list) -> None:
        """``flags, output, layer_offset, weights_offset, bn_offset, act_offset``; the offsets are file offsets."""
        fields = words.take(5)
        if fields is None:
            return
        output, layer_at, weights_at, bn_at, act_at = fields
        node["outputs"] = [f"main:{output}"]
        config = self._read(layer_at, 96)
        if len(config) < 96:
            return
        q = struct.unpack("<12Q", config)
        node["inputs"] = [f"kpu:{q[1] & 0xFFFFFFFF}"]
        node["outputs"].append(f"kpu:{q[1] >> 32}")
        in_channels, out_channels = (q[2] & 0x3FF) + 1, (q[2] >> 32 & 0x3FF) + 1
        kernel = 3 if q[4] & 7 else 1
        depthwise = bool(q[0] >> 3 & 1)
        node["attributes"].update(
            in_channels=in_channels, out_channels=out_channels, kernel=kernel, depthwise=depthwise,
            pool_type=q[4] >> 4 & 0xF, output_width=(q[3] >> 32 & 0x3FF) + 1, output_height=(q[3] >> 42 & 0x1FF) + 1,
        )
        shape = [out_channels, kernel, kernel] if depthwise else [in_channels, out_channels, kernel, kernel]
        index = node["index"]
        record = self._tensor(f"layer{index}.weights", "U8", shape, weights_at, index)
        tensors.append(record)
        node["inputs"].append(record["name"])
        node["attributes"]["batch_norm"] = dict(offset=bn_at, length=8 * out_channels)
        node["attributes"]["activation"] = dict(offset=act_at, length=16 * 8 + 16)

    def _v4_range(self, words: _Words, node: dict, tensors: list, key: str) -> Optional[str]:
        found = words.take(4)
        if found is None:
            return None
        memory, dtype, start, size = found
        space = meta.V4_MEMORY[memory] if memory < len(meta.V4_MEMORY) else f"memory{memory}"
        name = f"{space}:{start}"
        node[key].append(name)
        constants = self._value()["constants"]
        if space == "const" and dtype < len(meta.V4_DTYPES) and start + size <= constants["length"]:
            kind = meta.V4_DTYPES[dtype]
            tensors.append(self._tensor(name, kind, [size // _WIDTH[kind]], constants["offset"] + start, node["index"]))
        return name

    def _v4_layer(self, entry: dict, node: dict, tensors: list) -> None:
        opcode = entry["type"]
        name, layout = meta.V4_NODES.get(opcode, (f"opcode_{opcode}", ""))
        node["op_type"] = name
        words = _Words(self._read(entry["offset"], entry["length"]))
        attributes = node["attributes"]
        if opcode == 0x01:
            self._v4_range(words, node, tensors, "outputs")
            head = words.take(3)
            if head and head[2] <= 1024:
                attributes.update(inner_size=head[0], outer_size=head[1])
                for _ in range(head[2]):
                    self._v4_range(words, node, tensors, "inputs")
                attributes["dims"] = words.take(head[2])
            return
        if opcode == 0x2002:
            return self._v4_kpu_conv(entry, words, node, tensors)
        for token in (layout or "").split():
            kind, _, field = token.partition(":")
            if kind in ("I", "O"):
                self._v4_range(words, node, tensors, "inputs" if kind == "I" else "outputs")
                continue
            found = words.take({"s": 4, "p": 2, "P": 8}.get(kind, 1))
            if found is None:
                return
            if kind == "s":
                attributes[field] = found
            elif kind == "p":
                attributes[field] = [_i32(v) for v in found]
            elif kind == "P":
                attributes[field] = [[_i32(found[i]), _i32(found[i + 1])] for i in range(0, 8, 2)]
            elif kind == "f":
                attributes[field] = _f32(found[0])
            elif kind == "e":
                names = meta.V4_ENUMS[field]
                attributes[field] = names[found[0]] if found[0] < len(names) else found[0]
            else:
                attributes[field] = _i32(found[0])
        self._v4_weights(entry, words, node, tensors)

    def _v4_weights(self, entry: dict, words: _Words, node: dict, tensors: list) -> None:
        """Arrays stored after the fixed fields of a body."""
        attributes, index = node["attributes"], node["index"]
        op = node["op_type"]
        plan: list = []
        if op in ("conv2d", "conv2d_transpose", "quantized_conv2d"):
            out, groups = attributes.get("out_channels", 0), attributes.get("groups", 0)
            if out <= 0 or groups <= 0 or "dilation_w" not in attributes:
                return
            shape = [out, attributes["input_shape"][1] // groups, attributes["filter_h"], attributes["filter_w"]]
            if min(shape) <= 0:
                return
            if op == "quantized_conv2d":
                plan = [("bias", "I32", [out]), ("weights", "U8", shape)]
            else:
                plan = [("weights", "F32", shape), ("bias", "F32", [out])]
        elif op in ("matmul", "quantized_matmul") and attributes.get("b_cols", 0) > 0:
            plan = [("bias", "F32" if op == "matmul" else "I32", [attributes["b_cols"]])]
        at = entry["offset"] + words.at
        for name, dtype, shape in plan:
            count = _WIDTH[dtype]
            for dim in shape:
                count *= dim
            if at + count > entry["offset"] + entry["length"]:
                return
            record = self._tensor(f"layer{index}.{name}", dtype, shape, at, index)
            tensors.append(record)
            node["inputs"].append(record["name"])
            at += count

    def _v4_kpu_conv(self, entry: dict, words: _Words, node: dict, tensors: list) -> None:
        """Output range, batches, then the KPU register block and its tables at relative offsets."""
        self._v4_range(words, node, tensors, "outputs")
        head = words.take(2)
        body = words.data
        if head is None or words.at + 96 > len(body):
            return
        q = struct.unpack_from("<12Q", body, words.at)
        at = words.at + 96
        node["inputs"].append(f"kpu:{q[1] & 0xFFFFFFFF}")
        node["outputs"].append(f"kpu:{q[1] >> 32}")
        in_channels, out_channels = (q[2] & 0x3FF) + 1, (q[2] >> 32 & 0x3FF) + 1
        kernel = 3 if q[4] & 7 else 1
        depthwise = bool(q[0] >> 3 & 1)
        node["attributes"].update(
            batches=head[0], in_channels=in_channels, out_channels=out_channels, kernel=kernel, depthwise=depthwise,
            output_width=(q[3] >> 32 & 0x3FF) + 1, output_height=(q[3] >> 42 & 0x1FF) + 1,
        )
        batch_norm = at + (q[4] >> 32)
        activation = batch_norm + 8 * out_channels + (q[7] >> 32)
        weights = activation + 144 + (q[5] >> 32)
        shape = [out_channels, kernel, kernel] if depthwise else [in_channels, out_channels, kernel, kernel]
        size = 1
        for dim in shape:
            size *= dim
        node["attributes"]["batch_norm"] = dict(offset=entry["offset"] + batch_norm, length=8 * out_channels)
        node["attributes"]["activation"] = dict(offset=entry["offset"] + activation, length=144)
        if weights + size <= len(body):
            index = node["index"]
            record = self._tensor(f"layer{index}.weights", "U8", shape, entry["offset"] + weights, index)
            tensors.append(record)
            node["inputs"].append(record["name"])

    def tensors(self) -> List[Dict[str, Any]]:
        """Weights and constants of V3/V4 layers. V5+ keeps them in ``.rdata`` without an index."""
        found: Dict[tuple, dict] = {}
        for _node, tensors in self._layers():
            for record in tensors:
                found.setdefault((record["name"], record["offset"]), record)
        return list(found.values())

    # -- functions (V5+) and graph -----------------------------------------

    def functions(self) -> List[Dict[str, Any]]:
        found = []
        for number, module in enumerate(self._value().get("modules", [])):
            text = next((s for s in module["sections"] if s["name"] == ".text"), None)
            for index, function in enumerate(module["functions"]):
                record = dict(module=number, kind=module["kind"], index=index, **function)
                if text and function["entrypoint"] + function["text_size"] <= text["length"]:
                    record["text_offset"] = text["offset"] + function["entrypoint"]
                for key in ("inputs", "outputs"):
                    if key in function:
                        record[key] = [
                            dict(
                                name=f"{meta.V5_MEMORY.get(v['location'], v['location'])}:{v['start']}",
                                type=meta.V5_DTYPES[v["datatype"]] if v["datatype"] < len(meta.V5_DTYPES) else None,
                                shape=v["shape"],
                            )
                            for v in function[key]
                        ]
                found.append(record)
        return found

    def graph(self) -> Dict[str, Any]:
        """V3/V4: layers joined by memory address. V5+: one node per function (its body is not decoded)."""
        value = self._value()
        version = value.get("version")
        nodes, edges, inputs, outputs, errors = [], [], [], [], []
        if version in (3, 4):
            producer: Dict[str, int] = {}
            for node, _tensors in self._layers():
                for name in node["inputs"]:
                    if name in producer:
                        edges.append(dict(producer=producer[name], tensor=name, consumer=node["index"]))
                for name in node["outputs"]:
                    producer[name] = node["index"]
                nodes.append(node)
            if version == 4:
                space = meta.V4_MEMORY
                inputs, outputs = (
                    [f"{space[r[0]] if r[0] < len(space) else r[0]}:{r[2]}" for r in value[key]] for key in ("inputs", "outputs")
                )
            elif version == 3:
                inputs = nodes[0]["inputs"][:1] if nodes else []
                outputs = [f"main:{o['address']}" for o in value.get("outputs", [])]
        else:
            for record in self.functions():
                nodes.append(
                    dict(
                        index=len(nodes), name=f"module{record['module']}.function{record['index']}", op_type=record["kind"],
                        inputs=[v["name"] for v in record.get("inputs", [])],
                        outputs=[v["name"] for v in record.get("outputs", [])],
                        attributes=dict(entrypoint=record["entrypoint"], text_size=record["text_size"]),
                    )
                )
            header = value.get("header", {})
            entry = [r for r in self.functions() if (r["module"], r["index"]) == (header.get("entry_module"), header.get("entry_function"))]
            if entry:
                inputs = [v["name"] for v in entry[0].get("inputs", [])]
                outputs = [v["name"] for v in entry[0].get("outputs", [])]
        return dict(nodes=nodes, edges=edges, inputs=inputs, outputs=outputs, errors=errors)
