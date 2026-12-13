"""TASK-83: XML export, import and ``Node.dump`` do not recurse on the depth of the data.

The default run uses 1,000 levels. The 100,000-level tests (and the 10,000-level
resume test) are marked ``slow``: run them with ``pytest -m slow``.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import io
import sys
from pathlib import Path
from typing import Any, Callable, Iterator, Tuple

import pytest
from load_harness import new_root, nodes_of, snapshot_digest, walk
from pparse_fixtures import file_extraction, quiet

import thirdparty.pparse.lib as pparse
from thirdparty.pparse import dump as dump_module
from thirdparty.pparse import steps as steps_module
from thirdparty.pparse.cli.formats import run_view, view_command
from thirdparty.pparse.dump import Dumper
from thirdparty.pparse.lib import xmlio

JSON = "thirdparty.pparse.lazy.json"
FIDELITIES = ["index", "values", "resume"]
DEPTHS = [pytest.param(1_000, id="1000"), pytest.param(100_000, id="100000", marks=pytest.mark.slow)]


@pytest.fixture(autouse=True)
def default_recursion_limit() -> Iterator[None]:
    """Run every test here with Python's default limit, whatever the test runner set."""
    saved = sys.getrecursionlimit()
    sys.setrecursionlimit(1000)
    try:
        yield
    finally:
        sys.setrecursionlimit(saved)


def arrays(depth: int) -> bytes:
    return b"[" * depth + b"7" + b"]" * depth


def objects(depth: int) -> bytes:
    return b'{"a":[' * depth + b"1" + b"]}" * depth


def parsed(tmp_path: Path, doc: bytes, name: str = "d.json") -> Tuple[Any, Any]:
    path = tmp_path / name
    path.write_bytes(doc)
    extraction = file_extraction(path)
    root = new_root(extraction, JSON, "json", {})
    with quiet():
        root.load()
    return extraction, root


def values_digest(root: Any) -> Tuple[int, str]:
    """Count and digest of every value under ``root`` (nodes by class and byte range), without recursion.

    ``snapshot_digest`` also covers each node's parse position, which only resume fidelity keeps.
    """
    digest = hashlib.sha1()
    count = 0
    for depth, v in walk(root):
        count += 1
        if isinstance(v, pparse.Node):
            entry: Any = (depth, "node", type(v).__name__, v.tell(), v.length())
        elif isinstance(v, (dict, list, tuple, set, frozenset)):
            entry = (depth, type(v).__name__, len(v))
        else:
            entry = (depth, type(v).__name__, repr(getattr(v, "key", v)))
        digest.update(repr(entry).encode())
    return count, digest.hexdigest()


def reloaded(path: Path, **options: Any) -> Any:
    return pparse.load_xml(str(path), **options).results()["json"]


# ----- acceptance criteria 1 and 2: save and load -----


@pytest.mark.parametrize("depth", DEPTHS)
@pytest.mark.parametrize("fidelity", FIDELITIES)
def test_deep_tree_saves_and_loads_to_the_same_values(depth: int, fidelity: str, tmp_path: Path) -> None:
    extraction, root = parsed(tmp_path, arrays(depth))
    out = tmp_path / "state.xml"
    pparse.save_xml(extraction, str(out), fidelity=fidelity)  # default options
    loaded = reloaded(out)
    with quiet():
        loaded.load()  # index fidelity leaves re-parseable nodes unloaded
    assert len(nodes_of(loaded)) == depth + 1
    assert values_digest(loaded) == values_digest(root)


def test_deep_maps_and_lists_inside_one_value_save_and_load(tmp_path: Path) -> None:
    """Plain containers nested inside one node's value (no child nodes) are walked the same way."""
    depth = 5_000
    extraction, root = parsed(tmp_path, b"[1]")
    value: Any = 1
    for i in range(depth):
        value = [value] if i % 2 else {"k": value, (1, 2): None}
    nodes_of(root)[-1]._value = [value]
    text = pparse.save_xml_string(extraction, fidelity="values")
    loaded = pparse.load_xml(text.encode()).results()["json"]
    at, levels = nodes_of(loaded)[-1]._value[0], 0
    while not isinstance(at, int):
        at = at[0] if isinstance(at, list) else at["k"]
        levels += 1
    assert (levels, at) == (depth, 1)


def test_save_xml_string_of_a_deep_tree(tmp_path: Path) -> None:
    extraction, root = parsed(tmp_path, objects(1_000))
    for fidelity in FIDELITIES:
        text = pparse.save_xml_string(extraction, fidelity=fidelity)
        loaded = pparse.load_xml(text.encode()).results()["json"]
        with quiet():
            loaded.load()
        assert values_digest(loaded) == values_digest(root)


@pytest.mark.slow
@pytest.mark.parametrize("fidelity", FIDELITIES)
def test_save_xml_string_of_a_100000_level_tree(fidelity: str, tmp_path: Path) -> None:
    extraction, root = parsed(tmp_path, arrays(100_000))
    text = pparse.save_xml_string(extraction, fidelity=fidelity, indent_max=0)  # the default limit gives 0.9 GB
    loaded = pparse.load_xml(text.encode()).results()["json"]
    del text
    with quiet():
        loaded.load()
    assert values_digest(loaded) == values_digest(root)


# ----- indentation (plan D1) -----


def _unindented(text: str) -> str:
    return "\n".join(line.lstrip(" ") for line in text.split("\n"))


def _widest_indent(text: str) -> int:
    return max(len(line) - len(line.lstrip(" ")) for line in text.split("\n"))


def test_indent_max_changes_only_leading_white_space(tmp_path: Path) -> None:
    extraction, root = parsed(tmp_path, arrays(120))  # 360 XML levels: deeper than the default limit
    full = pparse.save_xml_string(extraction, indent_max=None)
    default = pparse.save_xml_string(extraction)
    capped = pparse.save_xml_string(extraction, indent_max=5)
    flat = pparse.save_xml_string(extraction, indent_max=0)

    assert _widest_indent(full) > 2 * xmlio.XML_INDENT_MAX
    assert _widest_indent(default) == 2 * xmlio.XML_INDENT_MAX
    assert _widest_indent(capped) == 10
    assert _widest_indent(flat) == 0 and flat.count("\n") == full.count("\n")
    assert _unindented(default) == _unindented(capped) == _unindented(flat) == _unindented(full)
    # Up to the limit, the lines are the ones an unlimited document has.
    limit = 2 * xmlio.XML_INDENT_MAX
    for line_full, line_default in zip(full.split("\n"), default.split("\n")):
        if len(line_full) - len(line_full.lstrip(" ")) <= limit:
            assert line_full == line_default

    reference = values_digest(root)
    for text in (full, default, capped, flat):
        loaded = pparse.load_xml(text.encode()).results()["json"]
        assert values_digest(loaded) == reference


def test_document_size_grows_with_the_depth_not_its_square(tmp_path: Path) -> None:
    sizes = []
    for depth in (1_000, 2_000):
        extraction, _ = parsed(tmp_path, arrays(depth), f"d{depth}.json")
        sizes.append(len(pparse.save_xml_string(extraction)))
    assert sizes[1] < 2.2 * sizes[0]


@pytest.mark.parametrize("bad", [-1, 1.5, True, "4"])
def test_indent_max_is_validated(bad: Any, tmp_path: Path) -> None:
    extraction, _ = parsed(tmp_path, b"[1]")
    with pytest.raises(ValueError):
        pparse.save_xml_string(extraction, indent_max=bad)


# ----- acceptance criterion 3: resume inside the nesting -----


@pytest.mark.parametrize("depth", [pytest.param(1_000, id="1000"), pytest.param(10_000, id="10000", marks=pytest.mark.slow)])
@pytest.mark.parametrize("where", [0.1, 0.5, 0.9])
def test_parse_interrupted_inside_the_nesting_resumes_from_saved_xml(depth: int, where: float, tmp_path: Path) -> None:
    doc = objects(depth)
    cut = int(len(doc) * where) + 3
    _, full = parsed(tmp_path, doc, "full.json")

    path = tmp_path / "d.json"
    path.write_bytes(doc[:cut])
    extraction = file_extraction(path)
    root = new_root(extraction, JSON, "json", {})
    with quiet(), pytest.raises(pparse.EndOfDataException):
        root.load()
    out = tmp_path / "state.xml"
    pparse.save_xml(extraction, str(out), fidelity="resume")

    path.write_bytes(doc)  # the file is completed in place
    resumed = reloaded(out, allow_append=True)
    assert not resumed._ctx._done
    with quiet():
        resumed.load()
    # At 0.9 the cut is in the closing brackets: the exact end of a finished node, which keeps its length.
    assert snapshot_digest(resumed, 0) == snapshot_digest(full, 0)


def test_a_node_that_ended_exactly_at_the_cut_keeps_its_length_after_resume(tmp_path: Path) -> None:
    doc = b"[[1],2]"
    path = tmp_path / "d.json"
    path.write_bytes(doc[:4])  # "[[1]": the inner array is complete and ends at the end of the data
    extraction = file_extraction(path)
    root = new_root(extraction, JSON, "json", {})
    with quiet(), pytest.raises(pparse.EndOfDataException):
        root.load()
    text = pparse.save_xml_string(extraction, fidelity="resume")
    path.write_bytes(doc)
    resumed = pparse.load_xml(text.encode(), allow_append=True).results()["json"]
    with quiet():
        resumed.load()
    _, full = parsed(tmp_path, doc, "full.json")
    assert [n.length() for n in nodes_of(resumed)] == [n.length() for n in nodes_of(full)]


# ----- hostile documents -----


def _nested_xml(depth: int, innermost: str, close: bool = True) -> bytes:
    """A document whose root node holds ``depth`` nested lists around ``innermost`` (written by hand)."""
    source = pparse.BytesIoData(io.BytesIO(b"[1]"))
    extraction = pparse.BytesExtraction(name="x.json", reader=pparse.Range(source.open(), source.length))
    new_root(extraction, JSON, "json", {})
    text = pparse.save_xml_string(extraction, fidelity="index")  # the node is not loaded: it has no <value>
    head, node, tail = text.partition("<node ")
    assert node and "<value" not in text
    opening = "<node " + tail[: tail.index(">") + 1].replace("/>", ">")
    body = '<value type="list">' + '<entry type="list">' * depth + innermost
    if close:
        body += "</entry>" * depth + "</value></node></result></results></pparse>"
    return (head + opening + body).encode()


def test_a_valid_hand_written_deep_document_loads() -> None:
    depth = 50_000
    root = pparse.load_xml(_nested_xml(depth, '<entry type="int">5</entry>')).results()["json"]
    at, levels = root._value, 0
    while isinstance(at, list):
        at, levels = at[0], levels + 1
    assert (levels, at) == (depth + 1, 5)


@pytest.mark.parametrize(
    "innermost,close",
    [
        ('<entry type="no-such-type">5</entry>', True),
        ('<entry type="ref" ref="n999"/>', True),
        ('<entry type="int">5</entry>', False),
        ('<entry type="node"><x/></entry>', True),
    ],
    ids=["unknown-type", "broken-ref", "cut-short", "bad-node-entry"],
)
def test_bad_content_deep_in_a_document_is_an_error_with_a_short_traceback(innermost: str, close: bool) -> None:
    import traceback
    import xml.etree.ElementTree as ET

    # (A document that just stops is reported by the XML parser itself, as before.)
    with pytest.raises((pparse.XmlImportError, ET.ParseError)) as caught:
        pparse.load_xml(_nested_xml(20_000, innermost, close))
    assert len(traceback.extract_tb(caught.value.__traceback__)) < 30


def test_a_value_that_cannot_be_exported_deep_in_a_tree_is_an_export_error(tmp_path: Path) -> None:
    extraction, root = parsed(tmp_path, arrays(3_000))
    innermost = nodes_of(root)[-1]
    innermost._value = [object()]
    with pytest.raises(pparse.XmlExportError, match="not a plain value") as caught:
        pparse.save_xml_string(extraction, fidelity="values")
    import traceback

    assert len(traceback.extract_tb(caught.value.__traceback__)) < 30
    innermost._value = [7]
    assert pparse.save_xml_string(extraction, fidelity="values")


# ----- acceptance criterion 4: dump -----


def _dump_lines(root: Any, path: Path) -> int:
    with open(path, "w", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        root.dump()
    count = 0
    with open(path, encoding="utf-8") as lines:
        for _ in lines:
            count += 1
    return count


@pytest.mark.parametrize("depth", DEPTHS)
def test_node_dump_prints_a_deep_tree(depth: int, tmp_path: Path) -> None:
    _, root = parsed(tmp_path, arrays(depth))
    # Per array: a <Node>, an <entry> for the nested node, and their closing lines; then the number.
    _, small = parsed(tmp_path, arrays(5), "small.json")
    assert _dump_lines(small, tmp_path / "small.txt") == 4 * 5 + 1
    assert _dump_lines(root, tmp_path / "dump.txt") == 4 * depth + 1


@pytest.mark.parametrize("depth", DEPTHS)
def test_view_print_of_a_deep_tree(depth: int, tmp_path: Path) -> None:
    path = tmp_path / "d.json"
    path.write_bytes(arrays(depth))
    args = argparse.Namespace(path=str(path), print=True, save_xml=None, breakpoint=False, verbose=0, log_level=[])
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        run_view(view_command("json"), args)
    text = out.getvalue()
    assert "RecursionError" not in text and "Traceback" not in text
    assert text.count('value_is="Node"') == depth


def test_dump_indent_max(tmp_path: Path) -> None:
    _, root = parsed(tmp_path, arrays(200))

    def dump(indent_max: Any) -> str:
        saved = Dumper.default_indent_max
        Dumper.default_indent_max = indent_max  # nested nodes print through the default dumper
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                root.dump()
        finally:
            Dumper.default_indent_max = saved
        return out.getvalue()

    full, default, capped, flat = dump(None), dump(dump_module.DUMP_INDENT_MAX), dump(6), dump(0)
    assert _widest_indent(full) > dump_module.DUMP_INDENT_MAX
    assert _widest_indent(default) == dump_module.DUMP_INDENT_MAX
    assert _widest_indent(capped) == 6
    assert _widest_indent(flat) == 0
    assert _unindented(full) == _unindented(default) == _unindented(capped) == _unindented(flat)
    assert Dumper(indent_max=3).indent_max == 3 and Dumper().indent_max == Dumper.default_indent_max
    with pytest.raises(ValueError):
        Dumper(indent_max=-1)


def test_a_node_class_with_a_plain_dump_override_still_prints() -> None:
    """Classes outside this package that override ``dump`` keep working (they are only not depth-safe)."""
    seen = []

    class Custom(pparse.Node):
        def dump(self, depth: int = 0, step: int = 2, dumper: Any = None) -> None:
            seen.append(depth)

    inner = Custom.synthetic(pparse.Cursor(pparse.BytesIoData(io.BytesIO(b"x")), 0), 1)
    lines: list = []
    Dumper(cb=lambda dst, value="": lines.append(value)).dump("entry", [inner])
    assert seen == [4] and len(lines) == 4


# ----- acceptance criterion 5: no call depth -----


def _deepest_stack(run: Callable[[], Any], names: Tuple[str, ...], files: Tuple[str, ...]) -> int:
    """Run ``run`` and return the most Python frames open when one of the functions ``names`` was entered."""
    deepest = 0

    def hook(frame: Any, event: str, arg: Any) -> None:
        nonlocal deepest
        if event == "call" and frame.f_code.co_name in names and frame.f_code.co_filename.endswith(files):
            count = 0
            while frame is not None:
                count += 1
                frame = frame.f_back
            deepest = max(deepest, count)

    saved = sys.getprofile()
    sys.setprofile(hook)
    try:
        run()
    finally:
        sys.setprofile(saved)
    return deepest


@pytest.mark.parametrize("fidelity", FIDELITIES)
def test_nesting_adds_no_call_depth_to_the_writer_and_the_reader(fidelity: str, tmp_path: Path) -> None:
    measured = []
    for depth in (10, 1_000):
        doc = objects(depth)
        path = tmp_path / f"d{depth}.json"
        path.write_bytes(doc[: len(doc) // 2 + 3])  # stopped inside the nesting: resume fidelity writes contexts
        extraction = file_extraction(path)
        root = new_root(extraction, JSON, "json", {})
        with quiet(), pytest.raises(pparse.EndOfDataException):
            root.load()
        text: list = []
        write = _deepest_stack(
            lambda: text.append(pparse.save_xml_string(extraction, fidelity=fidelity)), ("start", "leaf", "end"), ("xmlio.py",)
        )
        raw = text[0].encode()
        read = _deepest_stack(lambda: pparse.load_xml(raw), ("next",), ("xmlio.py",))
        assert write and read
        measured.append((write, read))
    assert measured[0] == measured[1]


def test_nesting_adds_no_call_depth_to_the_dumper(tmp_path: Path) -> None:
    measured = []
    for depth in (10, 1_000):
        _, root = parsed(tmp_path, objects(depth), f"d{depth}.json")
        with quiet():
            measured.append(_deepest_stack(root.dump, ("_spacer",), ("dump.py",)))
    assert measured[0] and measured[0] == measured[1]


def test_the_measurement_sees_recursion() -> None:
    """The check above can tell the difference: a recursive walk grows with the nesting."""

    def spacer_at(depth: int) -> None:
        if depth:
            spacer_at(depth - 1)
        else:
            Dumper()._spacer(0)

    shallow = _deepest_stack(lambda: spacer_at(3), ("_spacer",), ("dump.py",))
    deeper = _deepest_stack(lambda: spacer_at(50), ("_spacer",), ("dump.py",))
    assert deeper == shallow + 47


def test_no_function_in_the_writer_reader_or_dumper_calls_itself() -> None:
    import thirdparty.pparse.lazy.pickle.node as pickle_node

    for module in (xmlio, dump_module, pickle_node, steps_module):
        tree = ast.parse(Path(module.__file__).read_text())
        for func in ast.walk(tree):
            if not isinstance(func, ast.FunctionDef):
                continue
            if module is pickle_node and "dump" not in func.name:
                continue  # pparse_repr there recurses; it is a follow-up (not part of XML or dump)
            calls = set()
            for n in ast.walk(func):
                if isinstance(n, ast.Call):
                    if isinstance(n.func, ast.Name):
                        calls.add(n.func.id)
                    elif isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id == "self":
                        calls.add(n.func.attr)
            if func.name in calls:
                # Allowed only as a step handed to the driver: ``yield self.<name>(...)``.
                yielded = {
                    n.value.func.attr
                    for n in ast.walk(func)
                    if isinstance(n, ast.Yield) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
                }
                assert func.name in yielded, (module.__name__, func.name)


# ----- command line -----


def _cli(*argv: str) -> str:
    """Run a pparse command line (the commands are registered here, not from installed entry points)."""
    from thirdparty.pparse.cli.pparse_json import register_pparse_json
    from thirdparty.pparse.cli.xmlstate import register_pparse_xmlstate
    from thirdparty.pparse.scan.cli import register_pparse_scan

    parser = argparse.ArgumentParser(prog="pparse")
    parser.add_argument("-v", "--verbose", action="count", default=0)
    parser.add_argument("--log-level", action="append", default=[])
    subparsers = parser.add_subparsers(dest="pparse_command", required=True)
    for register in (register_pparse_json, register_pparse_xmlstate, register_pparse_scan):
        register(subparsers)
    args = parser.parse_args(list(argv))
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        args.func(args)
    return out.getvalue()


@pytest.mark.parametrize("flag,widest", [(None, 2 * xmlio.XML_INDENT_MAX), ("5", 10), ("0", 0), ("none", None)])
def test_cli_xml_indent_max(flag: Any, widest: Any, tmp_path: Path) -> None:
    path = tmp_path / "d.json"
    path.write_bytes(arrays(120))
    out = tmp_path / "state.xml"
    extra = [] if flag is None else ["--xml-indent-max", flag]
    _cli("json", "view", str(path), "--save-xml", str(out), *extra)
    indent = _widest_indent(out.read_text())
    assert indent > 2 * xmlio.XML_INDENT_MAX if widest is None else indent == widest
    assert len(nodes_of(reloaded(out))) == 121

    scan_out = tmp_path / "scan.xml"
    _cli("scan", str(path), "--save-xml", str(scan_out), "--fidelity", "values", *extra)
    indent = _widest_indent(scan_out.read_text())  # a scan loads only a few levels of this file
    assert indent == widest if flag in ("5", "0") else indent > 10


@pytest.mark.parametrize("flag,widest", [(None, dump_module.DUMP_INDENT_MAX), ("6", 6), ("0", 0), ("none", None)])
def test_cli_dump_indent_max(flag: Any, widest: Any, tmp_path: Path) -> None:
    path = tmp_path / "d.json"
    path.write_bytes(arrays(200))
    extra = [] if flag is None else ["--dump-indent-max", flag]
    before = Dumper.default_indent_max
    text = _cli("json", "view", str(path), "--print", *extra)
    assert text.count('value_is="Node"') == 200
    indent = _widest_indent(text)
    assert indent > dump_module.DUMP_INDENT_MAX if widest is None else indent == widest
    assert Dumper.default_indent_max == before

    out = tmp_path / "state.xml"
    _cli("json", "view", str(path), "--save-xml", str(out))
    again = _cli("xmlstate", "load", str(out), "--print", *extra)
    assert _widest_indent(again) > dump_module.DUMP_INDENT_MAX if widest is None else _widest_indent(again) == widest


def test_cli_rejects_a_bad_indent_limit(tmp_path: Path) -> None:
    from thirdparty.pparse.cli.xmlstate import indent_limit

    assert (indent_limit("12"), indent_limit("0"), indent_limit("None")) == (12, 0, None)
    for bad in ("-1", "x", "1.5"):
        with pytest.raises(ValueError):
            indent_limit(bad)
