"""Reading a Paddle program for the names of its parameters (docs/formats/FORMAT-paddle.md, "Name mapping").

A ``.pdiparams`` file stores no names. Its records are the program's persistable variables of block 0, without
``FEED_MINIBATCH``, ``FETCH_LIST`` and ``RAW``, in Python ``sorted()`` order (E3, three pairs, no mismatch).

Three sources, all giving ``[{"name", "dtype", "dims"}, ...]`` (dtype as a pparse name or ``None``):

- ``program_persistables``: a parsed ``ProgramDesc`` (protobuf nodes); ``None`` while a needed node is not loaded.
- ``pir_persistables``: a parsed PIR JSON program; parameter ops ``"#": "p"`` with ``A[3]`` the name.
- ``raw_persistable_names``: the raw bytes of a ``ProgramDesc``, names only, by a bounded wire walk. Claim
  functions use it; they must not build a parse tree.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterator, List, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.paddle import meta

# PIR dtype spelling (``0.t_f32``) -> pparse dtype name.
PIR_DTYPES = {
    "f16": "F16", "bf16": "BF16", "f32": "F32", "f64": "F64", "i8": "I8", "i16": "I16", "i32": "I32", "i64": "I64",
    "u8": "U8", "u16": "U16", "u32": "U32", "u64": "U64", "bool": "BOOL", "c64": "C64", "c128": "C128",
}  # fmt: skip
PIR_HEAD = re.compile(rb'"base_code"\s*:\s*\{[^{}]*"magic"\s*:\s*"pir"')


def is_pir_head(head: bytes) -> bool:
    """A PIR program starts with ``{"base_code": {"magic": "pir", ...``."""
    return head.lstrip(b" \t\r\n\xef\xbb\xbf")[:1] == b"{" and PIR_HEAD.search(head[:512]) is not None


def sibling_names(program_name: str) -> Dict[str, List[str]]:
    """Names of the companions of a program file, by role, in the order they are tried."""
    if program_name.endswith(".pdmodel"):
        stem = program_name[: -len(".pdmodel")]
        return {"params": [stem + ".pdiparams"], "info": [stem + ".pdiparams.info"]}
    if program_name.endswith(".json"):
        stem = program_name[: -len(".json")]
        return {"params": [stem + ".pdiparams"], "info": [stem + ".pdiparams.info"]}
    if program_name == "__model__":
        return {"params": ["__params__", "params"], "info": []}
    if program_name == "model":
        return {"params": ["params", "__params__"], "info": []}
    return {"params": [], "info": []}


# ----- parsed ProgramDesc -----


def _value(node: Any) -> Optional[Any]:
    """``node.value`` of a loaded node (or a plain value); ``None`` when the node is not loaded yet."""
    if isinstance(node, pparse.Node):
        return node.value if node.is_complete() else None
    return node


def _flat(values: Any) -> Optional[List[Any]]:
    out: List[Any] = []
    for item in values or []:
        item = _value(item)
        if item is None:
            return None
        out.extend(item) if isinstance(item, (list, tuple)) else out.append(item)
    return out


def program_persistables(root: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """Sorted persistable variables of block 0 from the root value of a protobuf ``ProgramDesc`` parse."""
    blocks = root.get("blocks") or []
    if not blocks:
        return []
    block = _value(blocks[0])
    if block is None:
        return None
    out = []
    for var_node in block.get("vars", []):
        var = _value(var_node)
        if var is None:
            return None
        if not var.get("persistable", 0):
            continue
        vtype = _value(var.get("type")) if var.get("type") is not None else {}
        if vtype is None:
            return None
        if vtype.get("type") in meta.NON_PARAMETER_VAR_TYPES:
            continue
        dtype: Optional[str] = None
        dims: List[int] = []
        dense = _value(vtype["dense_tensor"]) if "dense_tensor" in vtype else {}
        tensor = _value(dense["tensor"]) if dense is not None and "tensor" in dense else {}
        if dense is None or tensor is None:
            return None
        if tensor:
            code = tensor.get("data_type")
            dtype = (meta.dtype_info(code) or (None,))[0] if isinstance(code, int) else None
            flat = _flat(tensor.get("dims"))
            if flat is None:
                return None
            dims = flat
        out.append({"name": var["name"], "dtype": dtype, "dims": dims})
    return sorted(out, key=lambda entry: entry["name"])


# ----- parsed PIR JSON -----


def _plain(node: Any) -> Any:
    value = node
    while isinstance(value, pparse.Node):
        value = value.value
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def pir_persistables(root: Any) -> List[Dict[str, Any]]:
    """Sorted parameters (``p`` ops) of the first block of a parsed PIR program."""
    program = _plain(root)
    out = []
    try:
        ops = program["program"]["regions"][0]["blocks"][0]["ops"]
    except (KeyError, IndexError, TypeError):
        return []
    for op in ops:
        if not isinstance(op, dict) or op.get("#") != "p":
            continue
        attrs = op.get("A")
        if not isinstance(attrs, list) or len(attrs) < 4 or not isinstance(attrs[3], str):
            continue
        dtype, dims = None, []
        result = op.get("O")
        try:
            desc = result["TT"]["D"]
            dtype = PIR_DTYPES.get(str(desc[0]["#"]).split(".t_", 1)[-1])
            dims = [d for d in desc[1] if isinstance(d, int)]
        except (KeyError, IndexError, TypeError):
            pass
        out.append({"name": attrs[3], "dtype": dtype, "dims": dims})
    return sorted(out, key=lambda entry: entry["name"])


# ----- raw ProgramDesc bytes (claims) -----


def _varint(data: bytes, pos: int) -> Optional[Tuple[int, int]]:
    value = 0
    for i in range(10):
        if pos + i >= len(data):
            return None
        byte = data[pos + i]
        value |= (byte & 0x7F) << (7 * i)
        if not byte & 0x80:
            return value, pos + i + 1
    return None


def _fields(data: bytes, start: int = 0, end: Optional[int] = None) -> Iterator[Tuple[int, int, Any]]:
    """``(number, wire type, value)``: a varint's value, or ``(offset, length)`` of a LEN payload. Stops at bad data."""
    pos = start
    end = len(data) if end is None else end
    while pos < end:
        key = _varint(data, pos)
        if key is None:
            return
        pos = key[1]
        number, wire = key[0] >> 3, key[0] & 7
        if wire == 0:
            val = _varint(data, pos)
            if val is None:
                return
            pos = val[1]
            yield number, wire, val[0]
        elif wire == 2:
            ln = _varint(data, pos)
            if ln is None or ln[1] + ln[0] > end:
                return
            yield number, wire, (ln[1], ln[0])
            pos = ln[1] + ln[0]
        elif wire == 1:
            pos += 8
        elif wire == 5:
            pos += 4
        else:
            return


def raw_persistable_names(data: bytes) -> List[str]:
    """Persistable variable names of block 0 of raw ``ProgramDesc`` bytes (no tree is built)."""
    names: List[str] = []
    for number, wire, value in _fields(data):
        if number != 1 or wire != 2:
            continue
        for bnum, bwire, bvalue in _fields(data, value[0], value[0] + value[1]):
            if bnum != 3 or bwire != 2:
                continue
            name: Optional[bytes] = None
            persistable = 0
            kind: Optional[int] = None
            for vnum, vwire, vvalue in _fields(data, bvalue[0], bvalue[0] + bvalue[1]):
                if vnum == 1 and vwire == 2:
                    name = data[vvalue[0] : vvalue[0] + vvalue[1]]
                elif vnum == 3 and vwire == 0:
                    persistable = vvalue
                elif vnum == 2 and vwire == 2:
                    for tnum, twire, tvalue in _fields(data, vvalue[0], vvalue[0] + vvalue[1]):
                        if tnum == 1 and twire == 0:
                            kind = tvalue
            if name is not None and persistable and kind not in meta.NON_PARAMETER_VAR_TYPES:
                names.append(name.decode("utf-8", errors="surrogateescape"))
        break  # block 0 only
    return sorted(names)
