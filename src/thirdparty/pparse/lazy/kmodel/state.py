"""Container tables of the five KModel layouts. Layer bodies, bytecode and section payloads stay unread.

Offsets in the root value are relative to the start of the file.
"""

from __future__ import annotations

import struct
from typing import Any

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow

MAX_ITEMS = 100_000
MAX_VALUES = 64


class KModelState(pparse.State):
    """Base class of KModel parser states."""


class Complete(KModelState, pparse.CompleteState):
    """Terminal state."""


def _at(ctx: Any) -> int:
    return ctx.tell() - SourceWindow(ctx.parser().source()).start


def _take(ctx: Any, offset: int, length: int, what: str) -> bytes:
    """``length`` bytes at file offset ``offset``, without moving."""
    window = SourceWindow(ctx.parser().source())
    data = window.read(window.start + offset, length)
    if len(data) < length:
        raise ctx.not_enough(length, len(data), what)
    return data


def _present(ctx: Any, offset: int, length: int, what: str) -> None:
    if length:
        _take(ctx, offset + length - 1, 1, what)


def _seek(ctx: Any, offset: int) -> None:
    ctx.seek(SourceWindow(ctx.parser().source()).start + offset)


def _check(count: int, what: str, limit: int = MAX_ITEMS) -> int:
    if count > limit:
        raise pparse.UnsupportedFormatException(f"implausible {what} count {count}")
    return count


def _finish(node: pparse.Node) -> object:
    ctx = node.ctx()
    window = SourceWindow(ctx.parser().source())
    if window.remaining(ctx.tell()):
        node._value["regions"].append(
            dict(kind="trailing", name="after the model", offset=_at(ctx), length=None, evidence="beyond the last record")
        )
    ctx._next_state(Complete)
    return pparse.ASCEND


class Header(KModelState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        head = bytes(ctx.peek_exact(8, "KModel header"))
        if head[:4] == b"LDMK":
            version = int.from_bytes(head[4:], "little")
            if version == 4:
                return self._v4(node)
            if version in (5, 6, 7):
                return self._modular(node, version)
            raise pparse.UnsupportedFormatException(f"unknown KModel version {version}")
        if int.from_bytes(head[:4], "little") == 3:
            return self._v3(node)
        raise pparse.UnsupportedFormatException("not a KModel (no LDMK magic or version 3)")

    def _v3(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        _, flags, arch, layers, max_start, main_mem, outputs = struct.unpack("<7I", _take(ctx, 0, 28, "KModel V3 header"))
        if arch or not layers:
            raise pparse.UnsupportedFormatException("not a KModel V3 header")
        _check(layers, "layer"), _check(outputs, "output")
        table = _take(ctx, 28, 8 * (outputs + layers), "KModel V3 tables")
        pairs = [struct.unpack_from("<2I", table, 8 * i) for i in range(outputs + layers)]
        offset = 28 + len(table)
        found = []
        for kind, size in pairs[outputs:]:
            found.append(dict(type=kind, offset=offset, length=size))
            offset += size
        node._value.update(
            version=3, header=dict(flags=flags, arch=arch, max_start_address=max_start, main_mem_usage=main_mem),
            outputs=[dict(address=a, size=s) for a, s in pairs[:outputs]], layers=found, regions=[],
        )
        ctx._next_state(Bodies)
        return pparse.AGAIN

    def _v4(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        _, _, flags, target, constants, main_mem, nodes, inputs, outputs, reserved = struct.unpack(
            "<10I", _take(ctx, 0, 40, "KModel V4 header")
        )
        if target > 1:
            raise pparse.UnsupportedFormatException(f"unknown KModel V4 target {target}")
        _check(nodes, "node"), _check(inputs, "input", MAX_VALUES), _check(outputs, "output", MAX_VALUES)
        head = 40 + 32 * inputs + 16 * outputs
        table = _take(ctx, 40, head - 40, "KModel V4 input and output ranges")
        ranges = lambda at, count: [list(struct.unpack_from("<4I", table, at + 16 * i)) for i in range(count)]
        _present(ctx, head, constants, "KModel V4 constants")
        headers = _take(ctx, head + constants, 8 * nodes, "KModel V4 node headers")
        offset = head + constants + 8 * nodes
        found = []
        for i in range(nodes):
            opcode, size = struct.unpack_from("<2I", headers, 8 * i)
            found.append(dict(type=opcode, offset=offset, length=size))
            offset += size
        node._value.update(
            version=4, header=dict(flags=flags, target=target, main_mem=main_mem, reserved0=reserved),
            inputs=ranges(0, inputs), input_shapes=ranges(16 * inputs, inputs), outputs=ranges(32 * inputs, outputs),
            constants=dict(offset=head, length=constants), layers=found, regions=[],
        )
        ctx._next_state(Bodies)
        return pparse.AGAIN

    def _modular(self, node: pparse.Node, version: int) -> object:
        ctx = node.ctx()
        words = struct.unpack("<8I", _take(ctx, 0, 32, "KModel header"))
        if version == 5:
            header_size, flags, alignment, modules, entry_module, entry_function = words[2:]
        else:
            flags, alignment, modules, entry_module, entry_function, _ = words[2:]
            header_size = 32
        if header_size < 32:
            raise pparse.UnsupportedFormatException(f"KModel header size {header_size}")
        _check(modules, "module", 64)
        _present(ctx, 0, header_size, "KModel header")
        node._value.update(
            version=version,
            header=dict(flags=flags, alignment=alignment, entry_module=entry_module, entry_function=entry_function),
            module_count=modules, modules=[], regions=[],
        )
        _seek(ctx, header_size)
        ctx._next_state(Module)
        return pparse.AGAIN


class Bodies(KModelState):
    """V3/V4: the layer table is already in the value; wait here until the last body is complete."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        last = node._value["layers"][-1] if node._value["layers"] else None
        if last:
            end = last["offset"] + last["length"]
            _present(ctx, 0, end, "KModel layer bodies")
            _seek(ctx, end)
        return _finish(node)


class Module(KModelState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        value = node._value
        if len(value["modules"]) == value["module_count"]:
            return _finish(node)
        version, offset = value["version"], _at(ctx)
        mempools = []
        if version == 5:
            data = _take(ctx, offset, 48, "KModel module header")
            _, header_size, size, pools, shared, sections, functions, _ = struct.unpack_from("<8I", data, 16)
            _check(pools, "mempool", MAX_VALUES), _check(shared, "shared mempool", MAX_VALUES)
            if header_size < 48:
                raise pparse.UnsupportedFormatException(f"KModel module header size {header_size}")
            table = _take(ctx, offset + header_size, 8 * (pools + shared), "KModel mempools")
            mempools = [dict(location=table[8 * i], size=int.from_bytes(table[8 * i + 4 : 8 * i + 8], "little")) for i in range(pools)]
            body = header_size + len(table)
        elif version == 6:
            data = _take(ctx, offset, 32, "KModel module header")
            _, size, sections, functions = struct.unpack_from("<4I", data, 16)
            body = 32
        else:
            data = _take(ctx, offset, 40, "KModel module header")
            _, sections, functions, _, size = struct.unpack_from("<4IQ", data, 16)
            body = 40
        _check(sections, "section", MAX_VALUES), _check(functions, "function")
        if size < body:
            raise pparse.UnsupportedFormatException(f"KModel module size {size} is smaller than its header")
        value["modules"].append(
            dict(
                kind=data[:16].split(b"\0")[0].decode("ascii", "replace"),
                version=int.from_bytes(data[16:20], "little"), offset=offset, length=size, mempools=mempools,
                function_count=functions, section_count=sections, functions=[], sections=[],
            )
        )
        _seek(ctx, offset + body)
        ctx._next_state(Record)
        return pparse.AGAIN


class Record(KModelState):
    """One function or one section of the current module."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        module = node._value["modules"][-1]
        if len(module["functions"]) < module["function_count"]:
            return self._function(node, module)
        if len(module["sections"]) < module["section_count"]:
            return self._section(node, module)
        end = module["offset"] + module["length"]
        _present(ctx, module["offset"], module["length"], "KModel module")
        _seek(ctx, end)
        ctx._next_state(Module)
        return pparse.AGAIN

    def _function(self, node: pparse.Node, module: dict) -> object:
        ctx = node.ctx()
        version, offset = node._value["version"], _at(ctx)
        if version == 5:
            words = struct.unpack("<8I", _take(ctx, offset, 32, "KModel function header"))
            header, size, input_pool, output_pool, inputs, outputs, entry, text = words
            found = dict(entrypoint=entry, text_size=text, input_pool_size=input_pool, output_pool_size=output_pool)
            minimum = 32
        elif version == 6:
            params, entry, text, size, sections, _ = struct.unpack("<6I", _take(ctx, offset, 24, "KModel function header"))
            found, minimum = dict(entrypoint=entry, text_size=text, parameters=params, sections=sections), 24
        else:
            params, sections, entry, text, size = struct.unpack("<2I3Q", _take(ctx, offset, 32, "KModel function header"))
            found, minimum = dict(entrypoint=entry, text_size=text, parameters=params, sections=sections), 32
        if size < minimum or offset + size > module["offset"] + module["length"]:
            raise pparse.UnsupportedFormatException(f"KModel function size {size} is out of range")
        _present(ctx, offset, size, "KModel function")
        if version == 5:
            _check(inputs, "function input", MAX_VALUES), _check(outputs, "function output", MAX_VALUES)
            data = _take(ctx, offset, size, "KModel function signature")
            at = max(header, 32)
            try:
                for key, count in (("inputs", inputs), ("outputs", outputs)):
                    ranges = [struct.unpack_from("<2BH2I", data, at + 12 * i) for i in range(count)]
                    at += 12 * count
                    found[key] = []
                    for location, dtype, shared, start, length in ranges:
                        rank = _check(struct.unpack_from("<I", data, at)[0], "dimension", MAX_VALUES)
                        shape = list(struct.unpack_from(f"<{rank}I", data, at + 4))
                        at += 4 + 4 * rank
                        found[key].append(
                            dict(location=location, datatype=dtype, start=start, size=length, shape=shape)
                        )
            except struct.error as error:
                raise pparse.UnsupportedFormatException("KModel function signature is cut short") from error
        module["functions"].append(dict(found, offset=offset, length=size))
        _seek(ctx, offset + size)
        return pparse.AGAIN

    def _section(self, node: pparse.Node, module: dict) -> object:
        ctx = node.ctx()
        version, offset = node._value["version"], _at(ctx)
        length = {5: 32, 6: 40, 7: 56}[version]
        data = _take(ctx, offset, length, "KModel section header")
        memory_size = None
        if version == 5:
            flags, start, size, _ = struct.unpack_from("<4I", data, 16)
        elif version == 6:
            flags, _, start, size, memory_size, _ = struct.unpack_from("<6I", data, 16)
        else:
            flags, _, _, start, size, memory_size = struct.unpack_from("<2I4Q", data, 16)
        body = offset + length + start
        if body + size > module["offset"] + module["length"]:
            raise pparse.UnsupportedFormatException("KModel section runs past its module")
        _present(ctx, body, size, "KModel section")
        name = data[:16].split(b"\0")[0].decode("ascii", "replace")
        module["sections"].append(dict(name=name, flags=flags, offset=body, length=size, memory_size=memory_size))
        _seek(ctx, (body + size + 7) & ~7)
        return pparse.AGAIN
