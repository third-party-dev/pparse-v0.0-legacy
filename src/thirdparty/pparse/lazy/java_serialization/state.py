"""Resumable, iterative Java serialization token and class-data walk."""

from __future__ import annotations


import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.java_serialization import layout

MAX_FIELDS = 4096
MAX_TASKS = 4096
MAX_PAYLOAD = 64 << 20
ARRAY_TYPES = {"descriptor", "array", "class", "enum", "object", "string", "long_string", "null"}


class JavaState(pparse.State):
    """Base class for Java object stream states."""


class JavaComplete(JavaState, pparse.CompleteState):
    """Terminal state."""


class JavaStart(JavaState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if ctx.read_exact(4, "Java stream header") != layout.MAGIC:
            raise pparse.UnsupportedFormatException("invalid Java Object Serialization version-5 header")
        node._value["version"] = 5
        ctx._next_state(JavaStream)
        return pparse.AGAIN


class JavaBytes(JavaState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        size = ctx.reader().length()
        pparse.memory.admit(size, "Java serialized byte payload")
        node._value = ctx.read_exact(size, "Java serialized bytes")
        ctx._next_state(JavaComplete)
        return pparse.ASCEND


class JavaStream(JavaState):
    XML_FIELDS = ("tasks", "handles", "epoch")

    def __init__(self) -> None:
        self.tasks = [{"action": "roots"}]
        self.handles: list[int] = []
        self.epoch = 0

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        offset = ctx.tell()
        task = self.tasks[-1]
        try:
            if len(self.tasks) > MAX_TASKS:
                raise ValueError("Java stream stack exceeds limit")
            action = task["action"]
            if action == "roots":
                if not ctx.peek(1) and ctx.reader().final_length() is not None:
                    ctx._next_state(JavaComplete)
                    return pparse.ASCEND
                self.tasks.append({"action": "token", "expected": "root"})
            elif action == "token":
                self._token(node, task)
            elif action == "finish":
                self._finish(self._records(node)[task["record"]], self._relative(ctx))
                self.tasks.pop()
            elif action == "class_fields":
                self._class_field(node, task)
            elif action == "object_body":
                self._object_body(node, task)
            elif action == "slots":
                self._slot(node, task)
            elif action == "fields":
                self._value_field(node, task)
            elif action == "items":
                self._item(task)
            elif action == "annotation":
                self._annotation(node, task)
        except pparse.EndOfDataException:
            ctx.seek(offset)
            raise
        except (ValueError, UnicodeError) as error:
            ctx.seek(offset)
            length = ctx.reader().final_length()
            relative = self._relative(ctx)
            node._value["opaque_suffix"] = self._region(
                "unsupported stream suffix", relative, None if length is None else length - relative, str(error),
            )
            ctx._next_state(JavaComplete)
            return pparse.ASCEND
        return pparse.AGAIN

    @staticmethod
    def _records(node: pparse.Node) -> list[dict]:
        return node._value["records"]

    @staticmethod
    def _relative(ctx: pparse.NodeContext) -> int:
        return ctx.tell() - ctx.reader().start()

    @staticmethod
    def _finish(record: dict, end: int) -> None:
        record["length"] = end - record["offset"]

    @staticmethod
    def _region(name: str, offset: int, length: int | None, evidence: str) -> dict:
        return dict(kind="opaque", name=name, offset=offset, length=length, evidence=evidence)

    def _handle(self, record: dict, ident: int) -> None:
        record["handle"] = layout.BASE_HANDLE + len(self.handles)
        record["epoch"] = self.epoch
        self.handles.append(ident)

    def _type(self, node: pparse.Node, ident: int) -> str:
        record = self._records(node)[ident]
        if record["type"] == "reference":
            record = self._records(node)[record["target"]]
        return record["type"]

    def _descriptor(self, node: pparse.Node, ident: int) -> tuple[int, dict]:
        record = self._records(node)[ident]
        if record["type"] == "reference":
            ident = record["target"]
            record = self._records(node)[ident]
        if record["type"] != "descriptor":
            raise ValueError("object has an invalid class descriptor")
        return ident, record

    @staticmethod
    def _utf(ctx: pparse.NodeContext) -> tuple[bytes, str]:
        length = ctx.read_u16(">")
        raw = bytes(ctx.read_exact(length, "Java modified UTF-8 value"))
        text = layout.modified_utf8(raw)
        return raw, text

    @staticmethod
    def _at_payload(ctx: pparse.NodeContext, size: int) -> pparse.Range:
        if not 0 <= size <= MAX_PAYLOAD:
            raise ValueError("serialized payload length exceeds limit")
        reader = ctx.reader().dup()
        start = reader.tell()
        if size:
            reader.seek(start + size - 1)
            if reader.tell() != start + size - 1 or not reader.peek(1):
                raise ctx.not_enough(size, max(0, reader.tell() - start), "Java serialized payload")
            reader.seek(start)
        return pparse.Range(reader, size)

    def _data_node(self, node: pparse.Node, reader: pparse.Range) -> pparse.Node:
        return node.ctx().parser().new_node(node, state=JavaBytes, reader=reader)

    @staticmethod
    def _validate(expected: str, token: str) -> None:
        if expected == "descriptor" and token not in ("descriptor", "null"):
            raise ValueError("invalid Java descriptor token or reference target")
        if expected == "string" and token not in ("string", "long_string"):
            raise ValueError("invalid Java string token or reference target")
        if expected == "value" and token not in ARRAY_TYPES:
            raise ValueError("invalid token in Java object data")

    def _token(self, node: pparse.Node, task: dict) -> None:
        ctx = node.ctx()
        start = self._relative(ctx)
        token = layout.TOKEN.get(ctx.read_u8())
        if token in (None, "proxy_descriptor", "exception", "end_block"):
            raise ValueError(f"unsupported Java token {token or 'code'}")
        expected = task["expected"]
        records = self._records(node)
        if len(records) >= ctx.parser().max_records:
            raise ValueError("Java record limit reached")
        ident = len(records)
        record = dict(type=token, offset=start, parent=task.get("parent"))
        children = []
        handle = False
        if token == "reference":
            wire = ctx.read_u32(">")
            target = wire - layout.BASE_HANDLE
            if not 0 <= target < len(self.handles):
                raise ValueError("Java handle is outside the current reset epoch")
            record.update(target=self.handles[target], target_handle=wire, target_epoch=self.epoch)
            self._validate(expected, self._type(node, self.handles[target]))
        else:
            self._validate(expected, token)
        if token in ("string", "long_string", "block", "long_block"):
            string = token in ("string", "long_string")
            width = {"string": 2, "long_string": 8, "block": 1, "long_block": 4}[token]
            size = int.from_bytes(ctx.read_exact(width, "Java payload size"), "big", signed=token.startswith("long"))
            reader = self._at_payload(ctx, size)
            relative = self._relative(ctx)
            record["payload"] = dict(offset=relative, length=size)
            if string and size <= ctx.parser().defer_bytes:
                raw = bytes(ctx.read_exact(size, "Java string"))
                try:
                    record["text"] = layout.modified_utf8(raw)
                except (ValueError, UnicodeError) as error:
                    record.update(
                        raw=raw, invalid=str(error), opaque=self._region("invalid Java string", relative, size, str(error)),
                    )
            else:
                record["bytes"] = self._data_node(node, reader)
                ctx.skip(size)
            if not string:
                record["opaque"] = self._region("block data", relative, size, "Java block-data framing")
            handle = string
        elif token == "descriptor":
            raw_name, name = self._utf(ctx)
            suid, flags, count = ctx.unpack(">qBH", "Java class descriptor")
            if (count > MAX_FIELDS or flags & ~0x1F or flags & layout.EXTERNAL and flags & layout.SERIALIZABLE
                    or flags & layout.BLOCK_DATA and not flags & layout.EXTERNAL):
                raise ValueError("invalid Java descriptor flags or field count")
            record.update(name=name, raw_name=raw_name, suid=suid, flags=flags, fields=[])
            children = [
                dict(action="finish", record=ident),
                dict(action="token", expected="descriptor", parent=ident, attach="super"),
                dict(action="annotation", record=ident),
                dict(action="class_fields", record=ident, remaining=count),
            ]
            handle = True
        elif token in ("object", "array", "class", "enum"):
            children = [
                dict(action="object_body", record=ident),
                dict(action="token", expected="descriptor", parent=ident, attach="descriptor"),
            ]
        elif token == "reset":
            if expected != "root":
                raise ValueError("Java reset inside an object or annotation")
            self.epoch += 1
            self.handles.clear()
            record["epoch"] = self.epoch
        if not children:
            self._finish(record, self._relative(ctx))
        records.append(record)
        if handle:
            self._handle(record, ident)
        if "parent" not in task:
            node._value["roots"].append(ident)
        else:
            parent = records[task["parent"]]
            if "attach" in task:
                parent[task["attach"]] = ident
            elif "type_field" in task:
                parent["fields"][task["type_field"]]["type_record"] = ident
            elif "slot" in task:
                parent["slots"][task["slot"]]["fields"][task["key"]] = {"record": ident}
            else:
                parent.setdefault("children", []).append(ident)
        self.tasks.pop()
        self.tasks.extend(children)

    def _class_field(self, node: pparse.Node, task: dict) -> None:
        ctx = node.ctx()
        if task["remaining"] == 0:
            self.tasks.pop()
            return
        code = chr(ctx.read_u8())
        if code not in layout.FIELDS:
            raise ValueError("invalid Java field type")
        raw_name, name = self._utf(ctx)
        record = self._records(node)[task["record"]]
        index = len(record["fields"])
        record["fields"].append(dict(kind=code, name=name, raw_name=raw_name))
        task["remaining"] -= 1
        if code in ("L", "["):
            self.tasks.append(dict(action="token", expected="string", parent=task["record"], type_field=index))

    def _object_body(self, node: pparse.Node, task: dict) -> None:
        ctx = node.ctx()
        ident = task["record"]
        records = self._records(node)
        record = records[ident]
        desc_id, descriptor = self._descriptor(node, record["descriptor"])
        token = record["type"]
        children = [dict(action="finish", record=ident)]
        if token == "enum":
            if not descriptor["flags"] & layout.ENUM:
                raise ValueError("Java enum has a non-enum descriptor")
            children.append(dict(action="token", expected="string", parent=ident, attach="constant"))
        elif token == "array":
            count = ctx.read_i32(">")
            name = descriptor["name"]
            if not name.startswith("[") or len(name) < 2 or count < 0:
                raise ValueError("invalid Java array descriptor or element count")
            code = name[1:]
            if code in layout.PRIMITIVE:
                size = count * layout.WIDTH[code]
                reader = self._at_payload(ctx, size)
                record["primitive"] = dict(kind=code, size=count, offset=self._relative(ctx), length=size)
                record["bytes"] = self._data_node(node, reader)
                ctx.skip(size)
            elif code.startswith(("L", "[")) and count <= ctx.parser().max_records:
                children.append(dict(action="items", record=ident, remaining=count))
            else:
                raise ValueError("unsupported Java array type or excessive count")
            record["count"] = count
        elif token == "object":
            ids = [desc_id]
            if not descriptor["flags"] & layout.EXTERNAL:
                seen = {desc_id}
                while "super" in descriptor and self._type(node, descriptor["super"]) != "null":
                    desc_id, descriptor = self._descriptor(node, descriptor["super"])
                    if desc_id in seen or len(seen) >= MAX_TASKS:
                        raise ValueError("cyclic or excessive Java superclass chain")
                    ids.append(desc_id)
                    seen.add(desc_id)
            record["slots"] = []
            children.append(dict(action="slots", record=ident, remaining=list(reversed(ids)), next_index=0))
        self._handle(record, ident)
        self.tasks.pop()
        self.tasks.extend(children)

    def _item(self, task: dict) -> None:
        if task["remaining"] == 0:
            self.tasks.pop()
        else:
            task["remaining"] -= 1
            self.tasks.append(dict(action="token", expected="value", parent=task["record"]))

    def _slot(self, node: pparse.Node, task: dict) -> None:
        ctx = node.ctx()
        index = task["next_index"]
        if index == len(task["remaining"]):
            self.tasks.pop()
            return
        ident = task["record"]
        records = self._records(node)
        desc = task["remaining"][index]
        descriptor = records[desc]
        flags = descriptor["flags"]
        children = []
        if flags & layout.EXTERNAL:
            if not flags & layout.BLOCK_DATA:
                raise ValueError("V1 Externalizable data has no generic boundary")
            children.append(dict(action="annotation", record=ident))
        elif flags & layout.SERIALIZABLE:
            if flags & layout.CUSTOM:
                count = self._collection(ctx, descriptor)
                children.append(dict(action="annotation", record=ident, profile_count=count, block_required=True))
            children.append(dict(action="fields", record=ident, descriptor=desc, slot=index, next_index=0))
        else:
            raise ValueError("object class is not serializable")
        records[ident]["slots"].append(dict(descriptor=desc, offset=self._relative(ctx), fields={}))
        task["next_index"] += 1
        self.tasks.extend(children)

    @staticmethod
    def _collection(ctx: pparse.NodeContext, descriptor: dict) -> int:
        spec = layout.COLLECTIONS.get(descriptor["name"])
        if not ctx.parser().collection_profile or spec is None:
            raise ValueError("unverified custom Java class-data slot")
        suid, fields, block_size, multiplier = spec
        observed = tuple((field["kind"], field["name"]) for field in descriptor["fields"])
        if descriptor["flags"] != 3 or descriptor["suid"] != suid or observed != fields:
            raise ValueError("custom class does not match the documented collection profile")
        width = sum(layout.WIDTH[kind] for kind, _ in fields)
        data = ctx.peek_exact(width + 2 + block_size, "Java collection slot")
        if data[width:width + 2] != bytes((0x77, block_size)):
            raise ValueError("invalid Java collection block framing")
        count = int.from_bytes(data[-4:], "big", signed=True)
        if count < 0 or count * multiplier > ctx.parser().max_records:
            raise ValueError("Java collection element count exceeds limits")
        if multiplier == 1 and int.from_bytes(data[:4], "big", signed=True) != count:
            raise ValueError("Java ArrayList counts disagree")
        return count * multiplier

    def _value_field(self, node: pparse.Node, task: dict) -> None:
        ctx = node.ctx()
        records = self._records(node)
        ident, index = task["record"], task["next_index"]
        fields = records[task["descriptor"]]["fields"]
        if index == len(fields):
            self.tasks.pop()
            return
        field = fields[index]
        key, code = field["name"], field["kind"]
        slot = records[ident]["slots"][task["slot"]]
        if code in layout.PRIMITIVE:
            at = self._relative(ctx)
            value, = ctx.unpack(layout.PRIMITIVE[code], "Java primitive field")
            slot["fields"][key] = dict(value=value, offset=at, length=layout.WIDTH[code])
        else:
            self.tasks.append(dict(action="token", expected="value", parent=ident, slot=task["slot"], key=key))
        task["next_index"] += 1

    def _annotation(self, node: pparse.Node, task: dict) -> None:
        ctx = node.ctx()
        at = self._relative(ctx)
        token = ctx.peek_exact(1, "Java annotation token")[0]
        count = task.get("profile_count")
        if token == 0x78:
            if count not in (None, 0) or task.get("block_required"):
                raise ValueError("Java collection annotation count disagrees with its frame")
            ctx.skip(1)
            ident = task["record"]
            self._records(node)[ident].setdefault("annotation_ends", []).append(at)
            self.tasks.pop()
            return
        expected = "annotation"
        if count is not None:
            if task.get("block_required"):
                task["block_required"] = False
            else:
                if count == 0 or token in (0x77, 0x7A):
                    raise ValueError("unexpected Java collection annotation content")
                task["profile_count"] -= 1
                expected = "value"
        self.tasks.append(dict(action="token", expected=expected, parent=task["record"]))
