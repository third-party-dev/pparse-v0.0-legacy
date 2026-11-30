"""Regression tests for the bugs fixed by Plan 1 §1 (B1-B12)."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

import thirdparty.pparse.lib as pparse
from thirdparty.pparse._xml import XmlEntry, XmlNode

from pparse_fixtures import bytes_extraction, om_bytes, quiet


# ----- B1: BytesExtraction(source=...) kept a None reader -----


def test_b1_source_extraction_reads_parent_data() -> None:
    parent = bytes_extraction(b"hello world", "parent.bin")
    child = pparse.BytesExtraction(name="child", source=parent)

    assert child.open().read(5) == b"hello"
    assert child.data() is parent.data()
    assert child.source() is parent
    assert child in parent.children()
    assert isinstance(child.provenance(), pparse.Slice)


def test_b1_reader_extraction_is_independent_of_given_reader() -> None:
    data = pparse.BytesIoData(io.BytesIO(b"abcdef"))
    reader = pparse.Range(data.open(), data.length)
    extraction = pparse.BytesExtraction(name="x", reader=reader)
    reader.read(3)
    assert extraction.open().read(3) == b"abc"
    assert isinstance(extraction.provenance(), pparse.Root)


def test_b1_requires_exactly_one_of_source_or_reader() -> None:
    with pytest.raises(ValueError):
        pparse.BytesExtraction(name="x")
    parent = bytes_extraction(b"x")
    with pytest.raises(ValueError):
        pparse.BytesExtraction(name="x", source=parent, reader=parent.open())


# ----- B2/B3/B4/B8: the stub importer was replaced by lib.xmlio (Plan 2); its
# behaviours (registry-only name resolution, unloaded nodes returned, absolute
# offsets, child extractions) are covered by tests/unit/test_xmlio.py.


# ----- B5/B6: XmlEntry <entry type="node" /> in maps and lists -----


def test_b5_b6_node_entries_in_maps_and_lists() -> None:
    xml = XmlNode(
        """
<value type="map">
  <entry type="node" name="one"><node id="a" /></entry>
  <entry type="list" name="many">
    <entry type="node"><node id="b" /></entry>
    <entry type="node"><node id="c" /></entry>
  </entry>
</value>"""
    )
    seen = []

    def node_cb(entry: XmlNode) -> str:
        assert entry.has_tag("entry")
        node_id = entry.get("node")["id"]
        seen.append(node_id)
        return node_id

    assert XmlEntry.using(xml, node_cb) == {"one": "a", "many": ["b", "c"]}
    assert seen == ["a", "b", "c"]


def test_unknown_entry_type_raises() -> None:
    with pytest.raises(ValueError):
        XmlEntry.as_map(XmlNode('<m><entry type="bogus" name="x">1</entry></m>'))


# ----- B7: Node.unload() -----


def test_b7_unload_resets_value() -> None:
    from pparse_fixtures import parse_with

    root = parse_with("thirdparty.pparse.lazy.json", bytes_extraction(b'{"a": 1}'), "json")
    assert root._value is not pparse.UNLOADED_VALUE
    root.unload()
    assert root._value is pparse.UNLOADED_VALUE


# ----- B9/B10: XML-format parser id, stub from_xml removed -----


def test_b9_xml_parser_default_id() -> None:
    from thirdparty.pparse.lazy.xml import configure_pparser

    parser = configure_pparser()(bytes_extraction(b"<a/>", "a.xml"))
    assert parser.id() == "xml"
    assert not hasattr(parser, "from_xml")


def test_b10_zip_parser_has_no_stub_from_xml() -> None:
    from thirdparty.pparse.lazy.zip import configure_pparser

    assert not hasattr(configure_pparser(), "from_xml")


# ----- B11: lib.__all__ -----


def test_b11_all_exports_exist() -> None:
    missing = [name for name in pparse.__all__ if not hasattr(pparse, name)]
    assert missing == []


# ----- B12: om/protobuf schema options -----


def test_b12_non_plain_options_are_rejected() -> None:
    from thirdparty.pparse.lazy.protobuf import configure_pparser
    from thirdparty.pparse.lazy.protobuf.meta import PbImport

    with pytest.raises(TypeError):
        configure_pparser(proto=PbImport())


def test_b12_om_parses_nested_protobuf_with_resource_options() -> None:
    from thirdparty.pparse.view.om import Om

    with quiet():
        om = Om().from_bytesio(io.BytesIO(om_bytes()))
    partition = om.root_node()._value["partition_table"]._value[0]
    model_def = partition._value["protobuf"]
    assert model_def.value == {"name": "m", "version": 5}

    parser = model_def.ctx().parser()
    assert parser.options()["relative_path"] == "proto/ge_ir.pb"
    assert "proto" not in parser.options()


def test_protobuf_pb_path_option(tmp_path: Path) -> None:
    from importlib import resources

    from thirdparty.pparse.lazy.protobuf import configure_pparser

    pb_path = resources.files("thirdparty.pparse.data") / "proto" / "ge_ir.pb"
    parser = configure_pparser(pb_path=str(pb_path), init_msgtype=".ge.proto.ModelDef")(bytes_extraction(b""))
    assert parser.schema.by_type_name(".ge.proto.ModelDef").type_name() == ".ge.proto.ModelDef"
