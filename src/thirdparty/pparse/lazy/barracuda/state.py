"""Barracuda states, in ``ModelLoader`` order; one record per step, each re-runnable on short data."""

from __future__ import annotations

from typing import Any, Callable

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow

MAX_STRING = 1 << 20
MAX_ARRAY = 1 << 16
MAX_LAYERS = 1 << 20
ALIGNMENT = 16
WEIGHT_TYPES = {0: ("F32", 4), 1: ("F16", 2)}


class BarracudaState(pparse.State):
    """Base class of Barracuda parser states."""


class Complete(BarracudaState, pparse.CompleteState):
    """Terminal state."""


def count(ctx: Any, what: str, limit: int) -> int:
    found = ctx.read_i32()
    if not 0 <= found <= limit:
        raise pparse.UnsupportedFormatException(f"implausible Barracuda {what} {found}")
    return found


def string(ctx: Any) -> str:
    """C# ``BinaryWriter``: the number of UTF-16 units, then the characters as UTF-8."""
    units = count(ctx, "string length", MAX_STRING)
    raw = bytearray()
    found = 0
    while found < units:
        chunk = ctx.read_exact(units - found, "Barracuda string")
        raw += chunk
        # Continuation bytes add no unit; a four-byte lead adds two.
        found += sum(0 if b & 0xC0 == 0x80 else 2 if b >= 0xF0 else 1 for b in chunk)
    while ctx.peek(1) and ctx.peek(1)[0] & 0xC0 == 0x80:
        raw += ctx.read_exact(1, "Barracuda string")
    return raw.decode("utf-8", errors="replace")


def ints(ctx: Any) -> list:
    length = count(ctx, "array length", MAX_ARRAY)
    return list(ctx.unpack(f"<{length}i", "Barracuda int array"))


def strings(ctx: Any) -> list:
    return [string(ctx) for _ in range(count(ctx, "string count", MAX_ARRAY))]


def atomic(ctx: Any, read: Callable[[], Any]) -> Any:
    """Run a multi-part read; on short data return to where it began."""
    start = ctx.tell()
    try:
        return read()
    except pparse.EndOfDataException:
        ctx.seek(start)
        raise


def relative(node: pparse.Node) -> int:
    ctx = node.ctx()
    return ctx.tell() - SourceWindow(ctx.parser().source()).start


class Header(BarracudaState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        raw = ctx.peek_int("i64")
        version = raw % 0xFF
        if not 16 <= version <= 20:
            raise pparse.UnsupportedFormatException(f"unsupported Barracuda version {raw}")
        ctx.skip(8)
        node._value.update(version=version, regions=[])
        if raw != version:
            node._value["raw_version"] = raw
        ctx._next_state(Inputs)
        return pparse.AGAIN


class Inputs(BarracudaState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()

        def read() -> tuple:
            inputs = [
                dict(name=string(ctx), shape=ints(ctx)) for _ in range(count(ctx, "input count", MAX_ARRAY))
            ]
            outputs = strings(ctx)
            memories = [
                dict(shape=ints(ctx), input=string(ctx), output=string(ctx))
                for _ in range(count(ctx, "memory count", MAX_ARRAY))
            ]
            return inputs, outputs, memories, count(ctx, "layer count", MAX_LAYERS)

        inputs, outputs, memories, layer_count = atomic(ctx, read)
        node._value.update(
            inputs=inputs, outputs=outputs, memories=memories, layer_count=layer_count, layers=[], elements=0
        )
        ctx._next_state(Layer)
        return pparse.AGAIN


class Layer(BarracudaState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        value = node._value
        if len(value["layers"]) == value["layer_count"]:
            ctx._next_state(WeightsHeader)
            return pparse.AGAIN

        def read() -> dict:
            name = string(ctx)
            kind, activation = ctx.unpack("<ii", "Barracuda layer type")
            ints(ctx), ints(ctx)  # written as two empty arrays
            pads, strides, pool = ints(ctx), ints(ctx), ints(ctx)
            axis, alpha, beta = ctx.unpack("<iff", "Barracuda layer attributes")
            ints(ctx)  # empty
            inputs = strings(ctx)
            tensors = []
            for _ in range(count(ctx, "tensor count", MAX_ARRAY)):
                tensor = dict(name=string(ctx), shape=ints(ctx))
                offset, itemsize, length = ctx.unpack("<qii", "Barracuda tensor extent")
                if offset < 0 or length < 0 or itemsize not in (1, 2, 4, 8) or offset + length >= 1 << 48:
                    raise pparse.UnsupportedFormatException("impossible Barracuda tensor extent")
                tensors.append(dict(tensor, offset=offset, itemsize=itemsize, length=length))
            return dict(
                name=name, type=kind, activation=activation, pads=pads, strides=strides, pool=pool, axis=axis,
                alpha=alpha, beta=beta, inputs=inputs, tensors=tensors,
            )

        layer = atomic(ctx, read)
        value["layers"].append(layer)
        value["elements"] = max([value["elements"], *(t["offset"] + t["length"] for t in layer["tensors"])])
        return pparse.AGAIN


class WeightsHeader(BarracudaState):
    """Version 20 stores one element type; version 19 on pads the weights to 16 bytes (a full 16 if aligned)."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        value = node._value
        width = None

        def read() -> None:
            nonlocal width
            if value["version"] >= 20:
                kind = ctx.read_i32()
                if kind not in WEIGHT_TYPES:
                    raise pparse.UnsupportedFormatException(f"unknown Barracuda weights type {kind}")
                value["weights_type"], width = WEIGHT_TYPES[kind]
            if value["version"] >= 19:
                offset = relative(node)
                padding = ALIGNMENT - offset % ALIGNMENT
                ctx.read_exact(padding, "Barracuda weights padding")
                value["regions"].append(
                    dict(kind="padding", name="weights alignment", offset=offset, length=padding, evidence="ModelWriter.Save")
                )

        atomic(ctx, read)
        sizes = {t["itemsize"] for layer in value["layers"] for t in layer["tensors"]}
        if width is None:
            if len(sizes) > 1:
                raise pparse.UnsupportedFormatException("Barracuda tensors disagree on the element size")
            width = sizes.pop() if sizes else 4
        value.update(item_size=width, data_offset=relative(node), data_length=value["elements"] * width, data=[])
        value["pending"] = [
            (t["offset"] * width, t["length"] * width) for layer in value["layers"] for t in layer["tensors"]
        ]
        ctx._next_state(Weights)
        return pparse.AGAIN


class Weights(BarracudaState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        value = node._value
        window = SourceWindow(ctx.parser().source())
        base = window.start + value["data_offset"]
        index = len(value["data"])
        if index < len(value["pending"]):
            offset, length = value["pending"][index]
            if length and not window.read(base + offset + length - 1, 1):
                raise ctx.not_enough(length, 0, "Barracuda weights")
            value["data"].append(
                ctx.parser().new_node(node, reader=window.data.open(base + offset), length=length, state=TensorData)
            )
            return pparse.AGAIN
        total = value["data_length"]
        if total and not window.read(base + total - 1, 1):
            raise ctx.not_enough(total, 0, "Barracuda weights")
        ctx.skip(total)
        value.pop("pending")
        value.pop("elements")
        value.pop("layer_count")
        ctx._next_state(Trailer)
        return pparse.AGAIN


class TensorData(BarracudaState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        node._value = ctx.read_exact(ctx.left(), "Barracuda tensor")
        ctx._next_state(Complete)
        return pparse.ASCEND


class Trailer(BarracudaState):
    """Optional provenance strings, warnings and (version >= 18) the metadata map."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        value = node._value
        window = SourceWindow(ctx.parser().source())
        remaining = window.remaining(ctx.tell())
        if remaining is None:
            raise ctx.not_enough(1, 0, "Barracuda model length")
        if remaining and value["version"] >= 18:

            def read() -> dict:
                trailer = dict(ir_source=string(ctx), ir_version=string(ctx), producer_name=string(ctx))
                trailer["warnings"] = [
                    [string(ctx), string(ctx)] for _ in range(count(ctx, "warning count", MAX_ARRAY))
                ]
                trailer["metadata"] = {
                    string(ctx): string(ctx) for _ in range(count(ctx, "metadata count", MAX_ARRAY))
                }
                return trailer

            value["trailer"] = atomic(ctx, read)
            remaining = window.remaining(ctx.tell())
        if remaining:
            value["regions"].append(
                dict(
                    kind="opaque", name="trailing bytes", offset=relative(node), length=remaining,
                    evidence="after the last structure ModelLoader reads",
                )
            )
        ctx._next_state(Complete)
        return pparse.ASCEND
