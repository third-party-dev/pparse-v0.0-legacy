"""Plan 1 §6: declared context/state fields, schema refs, resumability."""

from __future__ import annotations

from typing import Any

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.node_context import (
    BASE_CONTEXT_ATTRS,
    state_is_resumable,
    state_undeclared_fields,
    state_xml_field_names,
    state_xml_fields,
    state_xml_restore,
)

from pparse_fixtures import FLATBUFFERS_SCHEMA, bytes_extraction, flatbuffers_bytes, parse_with


def test_every_context_class_declares_fields_consistently() -> None:
    registry = pparse.default_registry()
    contexts = {registry.type(n) for n in registry.types() if issubclass(registry.type(n), pparse.NodeContext)}
    assert len(contexts) >= 6
    for cls in contexts:
        names = cls.xml_field_names()
        assert len(names) == len(set(names)), cls
        assert not set(names) & set(BASE_CONTEXT_ATTRS), cls


def test_base_fields_summary() -> None:
    root = parse_with("thirdparty.pparse.lazy.json", bytes_extraction(b' {"a": 1}'), "json")
    base = root.ctx()._xml_base_fields()
    assert base["reader"]["kind"] == "range" and base["reader"]["start"] == 0
    assert base["start"] == 0
    assert base["states"][-1][0].startswith("Json")
    assert base["descendants"] == []


def test_json_context_round_trip() -> None:
    from thirdparty.pparse.lazy.json.node import NodeContext

    root = parse_with("thirdparty.pparse.lazy.json", bytes_extraction(b'{"a": 1}'), "json")
    ctx = root.ctx()
    assert isinstance(ctx, NodeContext)
    ctx.set_key("k")
    fields = ctx._xml_fields()
    assert fields == {"_key_reg": "k", "json_top": ctx.json_top}

    ctx.set_key(None)
    ctx._xml_restore(fields)
    assert ctx.key() == "k"
    with pytest.raises(KeyError):
        ctx._xml_restore({"_not_declared": 1})


def test_json_state_fields() -> None:
    from thirdparty.pparse.lazy.json.state import JsonParsingNumber, JsonParsingString

    state = JsonParsingString()
    assert state_xml_field_names(JsonParsingString) == ("str_bytes",)
    assert state_xml_fields(state) == {"str_bytes": [b'"']}
    state_xml_restore(state, {"str_bytes": [b'"', b"x"]})
    assert state.str_bytes == [b'"', b"x"]
    assert state_undeclared_fields(JsonParsingNumber()) == []
    with pytest.raises(KeyError):
        state_xml_restore(state, {"nope": 1})


def test_zip_entry_states_are_resumable() -> None:
    from thirdparty.pparse.lazy.zip.state import (
        ZipParsingContinueDecompress,
        ZipParsingEntryBytes,
        ZipParsingEntryData,
        ZipParsingEntryDescriptor,
        ZipParsingMagic,
    )

    for cls in (ZipParsingEntryData, ZipParsingEntryDescriptor, ZipParsingEntryBytes):
        assert state_is_resumable(cls()) and state_undeclared_fields(cls()) == []
    # Format version 1's decompression state, kept so older documents load, restarts its entry.
    state = ZipParsingContinueDecompress()
    assert not state_is_resumable(state)
    assert state.xml_restart_state == "ZipParsingContinueDecompress"
    assert state_undeclared_fields(state) == []  # decompressor is XML_TRANSIENT
    assert "decompressor" not in state_xml_fields(state)
    assert state_is_resumable(ZipParsingMagic())


# ----- schema refs (§6.2) -----


def test_protobuf_schema_refs_round_trip_every_descriptor() -> None:
    from thirdparty.pparse.lazy.protobuf import configure_pparser

    parser = configure_pparser(pkg_namespace="thirdparty.pparse.data", relative_path="proto/onnx.pb")(
        bytes_extraction(b"")
    )
    schema = parser.schema
    count = 0
    for msg in schema.db.values():
        assert schema.resolve(schema.ref(msg)) is msg
        for field in msg._by_name.values():
            assert schema.resolve(schema.ref(field)) is field
            count += 1
    assert count > 100
    assert schema.ref(schema.by_type_name(".onnx.ModelProto")) == ".onnx.ModelProto"
    with pytest.raises(TypeError):
        schema.ref({"not": "a descriptor"})


def test_protobuf_context_encodes_schema_refs(yolo: Any) -> None:
    from thirdparty.pparse.view.onnx import Onnx

    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        onnx = Onnx().open_fpath(str(yolo("yolov5su.onnx")))
    graph = onnx.root_node()._value["graph"]
    fields = graph.ctx()._xml_fields()
    assert fields["_type_desc"] == ".onnx.GraphProto"
    assert fields["_field"] == ".onnx.ModelProto#graph"

    type_desc = graph.ctx()._type_desc
    graph.ctx()._xml_restore(fields)
    assert graph.ctx()._type_desc is type_desc


def test_flatbuffers_schema_refs_round_trip_every_descriptor() -> None:
    from thirdparty.pparse.lazy.flatbuffers import configure_pparser

    parser = configure_pparser(pkg_namespace="thirdparty.pparse.data", relative_path="fbs/tflite/schema.json")(
        bytes_extraction(b"")
    )
    schema = parser.schema
    raw = schema._schema
    descs = []
    for obj in raw["objects"]:
        descs.append(obj)
        descs.extend(obj.get("fields", []))
    for enum in raw["enums"]:
        descs.append(enum)
        descs.extend(enum.get("values", []))
    for desc in descs:
        assert schema.resolve(schema.ref(desc)) is desc
    assert len(descs) > 500
    with pytest.raises(TypeError):
        schema.ref(dict(raw["objects"][0]))  # equal content, different object
    with pytest.raises(KeyError):
        schema.resolve("obj:999999")


def test_flatbuffers_context_round_trip() -> None:
    root = parse_with(
        "thirdparty.pparse.lazy.flatbuffers",
        bytes_extraction(flatbuffers_bytes()),
        "flatbuffers",
        json_schema=FLATBUFFERS_SCHEMA,
    )
    table = root._value["root_table"]
    ctx = table.ctx()
    fields = ctx._xml_fields()
    assert fields["_type_desc"] == "obj:0"
    assert fields["_field_count"] == 2
    assert all(isinstance(n, pparse.Node) for n in fields["_fields"].values())

    ctx._type_desc = None
    ctx._xml_restore(fields)
    assert ctx._type_desc is FLATBUFFERS_SCHEMA["objects"][0] or ctx._type_desc["name"] == "T"
    assert ctx._xml_undeclared() == []
