from __future__ import annotations

import argparse
import io
from pathlib import Path

import pytest
from google.protobuf import any_pb2, descriptor_pb2, struct_pb2, text_format

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.cli.pparse_protobuf_text import register_pparse_protobuf_text
from thirdparty.pparse.lazy.protobuf_text import MODULE, probe
from thirdparty.pparse.lib.identify import ProbeInput, Rank
from thirdparty.pparse.view.protobuf_text import ProtobufText

from fixtures_protobuf_text import CAFFE, CAFFE2, GRAPH
from pparse_fixtures import bytes_extraction, deep, file_extraction, parse_with


def parsed(data: bytes) -> ProtobufText:
    return ProtobufText(tolerant=False).from_bytesio(io.BytesIO(data))


def match(data: bytes, fname: str = "data.pbtxt"):
    return probe(ProbeInput(name=fname, path=fname, size=len(data), head=data))


@pytest.mark.parametrize(
    "data, names",
    [
        (GRAPH, ["node", "node", "versions"]),
        (CAFFE, ["name", "input", "input_shape", "layer"]),
        (CAFFE2, ["name", "external_input", "op", "external_output"]),
    ],
)
def test_model_configs(data, names):
    assert match(data).rank == Rank.STRUCTURE
    obj = parsed(data)
    fields = list(obj.fields())
    assert [field["name"] for field in fields] == names
    for field in fields:
        assert data[field["offset"] :].startswith(field["name"].encode())
    if data is GRAPH:
        one, two = obj.fields("node")
        assert next(obj.fields("name", one["value"]))["value"] == b"input"
        assert next(obj.fields("name", two["value"]))["value"] == b"output"
        nested = obj.to_python()[1]["value"][-1]
        assert nested["kind"] == "list"
        assert [item["value"] for item in nested["value"]] == [b"input", b"input:1"]


def test_lexical_kinds_names_and_trivia():
    data = rb"""# heading
    [proto.ext]: "mix" '\a\b\f\n\r\t\v\?\\\'\xFF\1234\0'  # Between parts.
        "\u2615\U0001F600"
    any { [type.googleapis.com / lost # across URL components
        / example.Payload] { flag: true } }
    items [ {}, <> ]; empty []
    number: [12, 034, 0X80, - # sign comment
      1., .5F, 2e+3, 4f, -inf, NaN, VALUE_10]
    """.replace(b"lost", b"prefix")
    obj = parsed(b"\xef\xbb\xbf" + data)
    values = obj.to_python()
    assert values[0]["name"] == "[proto.ext]"
    expected = b"mix\a\b\f\n\r\t\v?\\'\xffS4\0" + "☕😀".encode()
    assert values[0]["value"] == expected
    assert values[1]["value"][0]["name"] == "[type.googleapis.com/prefix/example.Payload]"
    assert values[1]["value"][0]["value"][0]["value"] == "true"
    assert [item["kind"] for item in values[2]["value"]] == ["message", "message"]
    assert values[3]["value"] == []
    assert [(item["kind"], item["value"]) for item in values[4]["value"]] == [
        ("integer", "12"),
        ("integer", "034"),
        ("integer", "0X80"),
        ("float", "-1."),
        ("float", ".5F"),
        ("float", "2e+3"),
        ("float", "4f"),
        ("identifier", "-inf"),
        ("identifier", "NaN"),
        ("identifier", "VALUE_10"),
    ]


def test_runtime_oracle():
    text = '''
    name: "example" '.proto'
    dependency: ["one.proto", "two.proto"]
    dependency: "three.proto"
    message_type: [{ name: "M" field: { number: 0x10 label: LABEL_REPEATED type: TYPE_BYTES } }]
    '''
    reference = text_format.Parse(text, descriptor_pb2.FileDescriptorProto())
    out = parsed(text.encode()).to_python()
    assert out[0]["value"].decode() == reference.name
    deps = [field["value"] for field in out if field["name"] == "dependency"]
    assert [item["value"].decode() for item in deps[0]] + [deps[1].decode()] == list(reference.dependency)
    message = out[3]["value"][0]["value"]
    assert message[0]["value"].decode() == reference.message_type[0].name
    number, label, kind = (item["value"] for item in message[1]["value"])
    field = reference.message_type[0].field[0]
    assert int(number, 0) == field.number
    assert descriptor_pb2.FieldDescriptorProto.Label.Value(label) == field.label
    assert descriptor_pb2.FieldDescriptorProto.Type.Value(kind) == field.type

    literal = r'''value: "\377" 'name' "\x00"'''
    reference_bytes = text_format.Parse(literal, any_pb2.Any())
    assert parsed(literal.encode()).to_python()[0]["value"] == reference_bytes.value
    numeric = "number_value: -2.5e2"
    reference_float = text_format.Parse(numeric, struct_pb2.Value())
    assert float(parsed(numeric.encode()).to_python()[0]["value"]) == reference_float.number_value


@pytest.mark.parametrize(
    "data, offset",
    [
        (b"x 42", 2),
        (b"x: 09", 3),
        (b"x: 10foo", 3),
        (b"x: +1", 3),
        (b"x: '\\q'", 4),
        (b"x: '\\400'", 4),
        (b"x: '\\uD800'", 4),
        (b"x: '\xff'", 4),
        (b"x: '\\x'", 4),
        (b"x: 'a\nb'", 5),
        (b"x: < a: 1 }", 10),
        (b"x: [1, {}]", 7),
        (b"x: [{}, 1]", 8),
        (b"x: [1 2]", 6),
        (b"x: [1,]", 6),
        (b"x: [[1]]", 4),
        (b"x [1]", 3),
        (b"[pkg.4ext]: 1", 0),
        (b"[type.googleapis.com/pkg.M]: 1", 29),
        (b"1: 2", 0),
        (b"}", 0),
    ],
)
def test_malformed_input_reports_byte_offset(data, offset):
    with pytest.raises(pparse.UnsupportedFormatException) as caught:
        parsed(data)
    assert caught.value.offset == offset


@pytest.mark.parametrize("data", [b"x:", b"x", b"x {", b"x: < f:", b"x: 'unterminated", b"x: 1e+", b"x: 0x", b"x: [1,"])
def test_incomplete_input_is_reported_as_partial(data):
    obj = parsed(data)
    assert isinstance(obj.errors[0], pparse.EndOfDataException)
    assert not obj.root_node().is_complete()


def test_empty_comments_and_non_utf8_bytes_value():
    assert parsed(b"").to_python() == []
    assert parsed(b" \t # a comment").to_python() == []
    assert parsed(rb"""data: "\377" """).to_python()[0]["value"] == b"\xff"


def test_resume_inside_a_message_at_every_byte(tmp_path: Path):
    data = rb"""root { x: 10f nums: [0x123, -2e4] # a long comment
    text: "x\u263a" 'foo\xff' [my.pkg.ext] < val: YES > x: 0 }"""
    name = tmp_path / "resume.pbtxt"
    expected = deep(parse_with(MODULE, bytes_extraction(data), "protobuf_text"))
    for cut in range(1, len(data)):
        name.write_bytes(data[:cut])
        ex = file_extraction(name)
        root = pparse.default_registry().parser(MODULE)()(ex).new_result_root()
        with pytest.raises(pparse.EndOfDataException):
            root.load()
        checkpoint = pparse.save_xml_string(ex, fidelity="resume")
        name.write_bytes(data)
        restored = pparse.load_xml(checkpoint.encode(), allow_append=True).results()["protobuf_text"]
        restored.load()
        assert deep(restored) == expected, cut


def test_embedded_window_and_nested_node_extents():
    buffer = bytes_extraction(b"header x { value: 13 } suffix")
    cursor = buffer.open()
    cursor.seek(7)
    parser = pparse.default_registry().parser(MODULE)().from_reader(pparse.Range(cursor, 15), parent=buffer)
    root = parser.new_result_root()
    root.load()
    field = root.value[0]
    assert field["offset"] == 7
    child = field["value"]
    assert child.tell() == 9
    assert child.length() == 13
    assert child.value[0]["value"] == "13"


def test_deep_messages_and_large_quoted_value():
    depth = 3000
    obj = parsed(b"a{" * depth + b'content: "' + b"z" * 16384 + b'"' + b"}" * depth)
    result = obj.to_python()
    for _ in range(depth):
        result = result[0]["value"]
    assert result[0]["value"] == b"z" * 16384


def test_probe_is_conservative():
    from test_load_order import CASES

    assert match(GRAPH, "d.txt").rank == Rank.STRUCTURE
    assert match(b"parameter:", "d.prototxt").rank == Rank.EXTENSION
    assert match(b"parameter:", "d.nntxt").rank == Rank.EXTENSION
    assert match(b"parameters: enabled", "settings.txt") is None
    assert match(b"foo: {\"json\": 1}", "d.txt") is None
    assert match(b"stuff", "d.pt") is None
    assert match(b"\x08\x00", "d.pbtxt") is None
    for name, case in CASES.items():
        if name not in ("protobuf-text", "mediapipe-text", "tf-text"):  # these are protobuf text
            assert match(case.doc, case.name) is None, name


def test_cli_view(tmp_path, capsys):
    path = tmp_path / "graph.pbtxt"
    path.write_bytes(GRAPH)
    cli = argparse.ArgumentParser()
    cli.set_defaults(verbose=0, log_level=[], breakpoint=False)
    register_pparse_protobuf_text(cli.add_subparsers(required=True))
    args = cli.parse_args(["protobuf-text", "view", "--print", str(path)])
    args.func(args)
    assert "DT_FLOAT" in capsys.readouterr().out


def test_comment_and_string_tokens_cross_read_windows():
    prefix = b"#" + b"z" * 4094
    value = (rb"\x00\u2615\\" * 1500) + b"tail"
    data = prefix + "🐈".encode() + b'\ntext: "' + value + b'"'
    expected = (b"\0" + "☕".encode() + b"\\") * 1500 + b"tail"
    assert next(parsed(data).fields())["value"] == expected
    with pytest.raises(pparse.UnsupportedFormatException) as caught:
        parsed(prefix + b"\xc3\xff")
    assert caught.value.offset == len(prefix)


def test_scanner_recognizes_graph_config_by_contents(tmp_path):
    from thirdparty.pparse.scan import ScanConfig, Scanner

    path = tmp_path / "graph.txt"
    path.write_bytes(GRAPH)
    result = Scanner(ScanConfig(parsers=["protobuf_text"])).scan(str(path))
    ex = next(iter(result.extractions.values()))
    assert len(list(ProtobufText(ex).fields("node"))) == 2


def test_short_declared_range_is_partial_even_after_complete_field():
    data = b"field: 42"
    source = bytes_extraction(data)
    parser = pparse.default_registry().parser(MODULE)().from_reader(pparse.Range(source.data().open(), len(data) + 3))
    with pytest.raises(pparse.EndOfDataException):
        parser.new_result_root().load()


def test_memory_mapped_input(tmp_path):
    path = tmp_path / "mmap.pbtxt"
    path.write_bytes(GRAPH)
    view = ProtobufText(tolerant=False).from_data(pparse.FileMmapData(path=str(path)))
    assert len(list(view.fields("node"))) == 2
    assert view.to_python() == parsed(GRAPH).to_python()


def test_resume_signature_after_empty_read_from_declared_range(tmp_path):
    path = tmp_path / "with-bom.pbtxt"
    data = b"\xef\xbb\xbfkey: VALUE"
    path.write_bytes(b"")
    source = pparse.FileData(path=str(path))
    extraction = pparse.BytesExtraction(name=path.name, reader=pparse.Range(source.open(), len(data)))
    root = pparse.default_registry().parser(MODULE)()(extraction).new_result_root()
    with pytest.raises(pparse.EndOfDataException):
        root.load()
    checkpoint = pparse.save_xml_string(extraction, fidelity="resume")
    path.write_bytes(data)
    imported = pparse.load_xml(checkpoint.encode(), allow_append=True)
    imported.results()["protobuf_text"].load()
    assert list(ProtobufText(imported).fields()) == list(parsed(data).fields())
