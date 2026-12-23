"""Parse a FlatBuffers buffer that sits inside another format."""

from __future__ import annotations

import functools
import json
from importlib import resources
from typing import Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow

from . import configure_pparser


@functools.lru_cache(maxsize=32)
def _schema(relative_path: str, root: str) -> dict:
    """A shipped schema with ``root`` as its root table (for schemas without, or with several, roots)."""
    with (resources.files("thirdparty.pparse.data") / relative_path).open("r") as fobj:
        schema = json.load(fobj)
    schema["root_table"] = next(entry for entry in schema["objects"] if entry["name"] == root)
    return schema


def embed(
    node: pparse.Node, label: str, length: int, relative_path: str, what: str, root: Optional[str] = None
) -> pparse.Node:
    """Queue a parse of the next ``length`` bytes as a child extraction and step over them.

    ``relative_path`` is the schema under ``thirdparty.pparse.data``. Raises ``EndOfDataException``, having
    consumed nothing, while the buffer is incomplete: FlatBuffers offsets may point anywhere in it.
    """
    ctx = node.ctx()
    source = ctx.parser().source()
    window = SourceWindow(source)
    position = ctx.tell()
    if length < 8:
        raise pparse.UnsupportedFormatException(f"{what} is too short for a FlatBuffers buffer")
    if not window.read(position + length - 1, 1):
        raise ctx.not_enough(length, window.remaining(position) or 0, what)
    child = pparse.BytesExtraction.child_of(
        source, f"{source.name()}/{label}", pparse.Range(window.data.open(position), length)
    )
    options = (
        dict(json_schema=_schema(relative_path, root))
        if root
        else dict(pkg_namespace="thirdparty.pparse.data", relative_path=relative_path)
    )
    parsed = configure_pparser(required_children=True, **options)(child, "flatbuffers").new_result_root(parent=node)
    ctx.queue(parsed, required=True)
    ctx.skip(length)
    return parsed
