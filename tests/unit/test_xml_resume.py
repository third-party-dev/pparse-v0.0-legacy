"""``lazy/xml`` stops for more data and goes on from there (TASK-84).

Each document is cut at many places. The first load of the truncated input may only raise
``EndOfDataException``; after the rest of the data arrives, loading again must give the tree
an uninterrupted load gives, both in memory and through saved XML state.

Nothing here asserts what the XML tree should look like, only that stopping changes nothing.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest
from load_harness import Trace, fixed_extraction, growing_extraction, new_root, snapshot
from pparse_fixtures import XML_DOC, deep, quiet, unwrap

import thirdparty.pparse.lib as pparse

XML = "thirdparty.pparse.lazy.xml"

NESTED = b'<?xml version="1.0"?>\n<!-- c --><a x="1" y="two"><b><c>t1</c><d/></b><?pi z?>tail<e k="v">text</e></a>\n'

# What the two documents above do not have: CDATA, markup in the prolog and the epilog,
# characters of 2, 3 and 4 bytes, and whitespace in every place the grammar allows it.
RICH = (
    '<?xml version="1.0" encoding="utf-8" ?>\n'
    "<?style a?>\n"
    "<!-- pré 日本 -->\n"
    '<röot  k = "vé日\U0001f600"  >\n'
    "  <![CDATA[ <x> ]] é ]]>\n"
    "  <!-- in 日 -->\n"
    "  <?do é?>\n"
    "  <empty />\n"
    "  tail \U0001f600 text\n"
    "</röot >\n"
    "<!-- after -->\n"
    "<?end?>\n"
).encode()

BOM = b"\xef\xbb\xbf" + b'<?xml version="1.0"?><a><b>t</b></a>\n'

# Every piece here is longer than the 256-character (up to 1024-byte) window a state reads.
_N = 2600
LONG = (
    b'<?xml version="1.0"?>' + b" " * _N + b"\n"
    b"<!--" + b"c" * _N + b"-->"
    b"<"
    + b"t" * _N
    + b" " * _N
    + b'v="'
    + b"a" * _N
    + b'">'
    + b"x" * _N
    + b"<![CDATA["
    + b"d" * _N
    + b"]]>"
    + b"<?pi "
    + b"p" * _N
    + b"?>"
    + b"</"
    + b"t" * _N
    + b" " * _N
    + b">"
    + b"\n" * _N
)

# Several attributes on one element, with empty, long-named and spaced-out ones.
ATTRS = b'<a first="1" second = "two"\n   third="" first-more="4"><b first="5" second="6"/></a>\n'
# Whole documents shorter than an XML declaration.
SHORT = b"<a/>"
SPACED = b"<ab />"

DOCS: Dict[str, bytes] = {
    "doc": XML_DOC,
    "nested": NESTED,
    "rich": RICH,
    "bom": BOM,
    "attrs": ATTRS,
    "short": SHORT,
    "spaced": SPACED,
}


def _long_cuts() -> List[int]:
    """A stride through the long document, plus the bytes around every window boundary."""
    cuts = set(range(1, len(LONG), 211))
    for edge in range(1024, len(LONG), 1024):
        cuts.update(range(edge - 3, edge + 4))
    cuts.update((len(LONG) - 1, len(LONG) - 2))
    return sorted(c for c in cuts if 0 < c < len(LONG))


def _cuts(name: str) -> List[int]:
    return _long_cuts() if name == "long" else list(range(1, len(DOCS[name])))


def _doc(name: str) -> bytes:
    return LONG if name == "long" else DOCS[name]


def _root(extraction: Any) -> pparse.Node:
    return new_root(extraction, XML, "xml", {})


def _full(doc: bytes) -> pparse.Node:
    root = _root(fixed_extraction(doc, "d.xml"))
    root.load()
    return root


def _attempt(root: pparse.Node) -> str:
    try:
        root.load()
    except Exception as e:  # the kind of exception is what is being tested
        return type(e).__name__
    return "ok"


@pytest.mark.parametrize("name", [*DOCS, "long"])
def test_the_complete_document_loads(name: str) -> None:
    with quiet():
        root = _full(_doc(name))
    assert root.is_complete()
    assert unwrap(root)["document"]["tag"]


@pytest.mark.parametrize("name", [*DOCS, "long"])
def test_resume_in_memory(name: str) -> None:
    """The source knows the document is not over, so every cut stops for more data and resumes."""
    doc = _doc(name)
    wrong: List[Tuple[int, str, str]] = []
    with quiet():
        expected = snapshot(_full(doc))
        for cut in _cuts(name):
            buf, extraction = growing_extraction(doc, cut, "d.xml")
            root = _root(extraction)
            first = _attempt(root)
            buf.seek(0, io.SEEK_END)
            buf.write(doc[cut:])
            second = _attempt(root)
            if first != "EndOfDataException" or second != "ok" or snapshot(root) != expected:
                wrong.append((cut, first, second))
    assert not wrong, f"{len(wrong)} cut points go wrong (cut, first load, resumed load): {wrong[:12]}"


def _parse_file(path: Path) -> Tuple[Any, pparse.Node]:
    data = pparse.FileData(path=str(path))
    extraction = pparse.BytesExtraction(name=path.name, reader=pparse.Range(data.open(), data.length))
    return extraction, pparse.default_registry().parser(XML)()(extraction, "xml").new_result_root()


# Where each document's root element is closed: from here on the bytes are a whole document.
ROOT_CLOSE = {
    "doc": "</root>",
    "nested": "</a>",
    "rich": "</röot >",
    "bom": "</a>",
    "attrs": "</a>",
    "short": "/>",
    "spaced": "/>",
}


def _root_end(name: str, doc: bytes) -> int:
    if name == "long":
        return len(doc.rstrip(b"\n"))
    close = ROOT_CLOSE[name].encode()
    return doc.rindex(close) + len(close)


@pytest.mark.parametrize("name", [*DOCS, "long"])
def test_resume_from_saved_state(name: str, tmp_path: Path) -> None:
    """Truncated file → save the parse (resume fidelity) → the file is completed → load the state, go on.

    A file that ends after the root element is closed, with nothing left open, is a whole
    document: nothing says more is coming, so the first load finishes and there is nothing
    to resume.
    """
    doc = _doc(name)
    path = tmp_path / "doc.xml"
    path.write_bytes(doc)
    with quiet():
        _extraction, full = _parse_file(path)
        full.load()
        expected = deep(full)
    end = _root_end(name, doc)
    wrong: List[Tuple[int, str]] = []
    for cut in _cuts(name):
        path.write_bytes(doc[:cut])
        with quiet():
            extraction, root = _parse_file(path)
            first = _attempt(root)
            if first == "ok" and cut >= end and doc[:cut].rstrip().endswith(b">"):
                continue
            if first != "EndOfDataException":
                wrong.append((cut, f"first load: {first}"))
                continue
            state = pparse.save_xml_string(extraction, fidelity="resume")
            path.write_bytes(doc)
            resumed = pparse.load_xml(state.encode(), allow_append=True).results()["xml"]
            second = _attempt(resumed)
            if second != "ok" or deep(resumed) != expected:
                wrong.append((cut, f"resumed: {second}"))
    assert not wrong, f"{len(wrong)} cut points go wrong: {wrong[:12]}"


@pytest.mark.parametrize(
    "bom,encoding",
    [(b"\xff\xfe", "utf-16-le"), (b"\xfe\xff", "utf-16-be")],
)
def test_a_cut_utf16_input_asks_for_more_data(bom: bytes, encoding: str) -> None:
    """UTF-16 is not supported, but a few bytes of it must not be reported as anything else."""
    doc = bom + '<?xml version="1.0"?><a/>'.encode(encoding)
    with quiet():
        for cut in range(1, 4):
            assert _attempt(_root(fixed_extraction(doc[:cut], "d.xml"))) == "EndOfDataException", cut
        assert _attempt(_root(fixed_extraction(doc, "d.xml"))) == "UnsupportedFormatException"


@pytest.mark.parametrize(
    "doc",
    [
        b'<a>t</a>\n',
        b"<a>t</a>",
        b"<a>t</a>\n  \n",
        b"<a>t</a><!-- c -->\n",
        b"<a>t</a>\n<?p q?>",
        b"<a>t</a><!-- c -->",
    ],
)
def test_a_whole_document_does_not_ask_for_more(doc: bytes) -> None:
    """The end of a file with nothing left open is the end of the document."""
    with quiet():
        assert _attempt(_root(fixed_extraction(doc, "d.xml"))) == "ok"


@pytest.mark.parametrize("doc", [b"<a>t</a><", b"<a>t</a>\n<", b"<a>t</a><!-- c -->\n<"])
def test_a_file_that_ends_in_a_lone_angle_bracket_is_not_whole(doc: bytes) -> None:
    with quiet():
        assert _attempt(_root(fixed_extraction(doc, "d.xml"))) == "EndOfDataException"


@pytest.mark.parametrize("tail", [b"\n", b"<!-- c -->", b"  <?p q?>  "])
def test_data_that_is_still_arriving_is_not_taken_for_the_end(tail: bytes) -> None:
    """Here the source says more is coming after the root element, so the load waits for it."""
    doc = b"<a>t</a>" + tail
    with quiet():
        expected = snapshot(_full(doc))
        buf, extraction = growing_extraction(doc, 8, "d.xml")
        root = _root(extraction)
        assert _attempt(root) == "EndOfDataException"
        buf.seek(0, io.SEEK_END)
        buf.write(doc[8:])
        assert _attempt(root) == "ok"
    assert snapshot(root) == expected


# ----- attribute names (TASK-86) -----


def test_every_attribute_has_its_own_name() -> None:
    with quiet():
        value = unwrap(_full(ATTRS))
    element = value["document"]
    assert element["attrib"] == {"first": "1", "second": "two", "third": "", "first-more": "4"}
    assert element["content"][0]["attrib"] == {"first": "5", "second": "6"}
    with quiet():
        assert unwrap(_full(NESTED))["document"]["attrib"] == {"x": "1", "y": "two"}


@pytest.mark.parametrize(
    "doc",
    [b'<a x="1" x="2"/>', b'<a x="1" y="2" x="1"></a>', b'<r><a x="" x=""/></r>'],
)
def test_a_repeated_attribute_name_is_rejected(doc: bytes) -> None:
    with quiet(), pytest.raises(pparse.UnsupportedFormatException, match="duplicate XML attribute 'x'"):
        _full(doc)


def test_the_same_name_on_two_elements_is_fine() -> None:
    with quiet():
        value = unwrap(_full(b'<a x="1"><b x="2"/><b x="3"/></a>'))
    assert [child["attrib"] for child in value["document"]["content"]] == [{"x": "2"}, {"x": "3"}]


# ----- documents shorter than an XML declaration (TASK-86) -----


@pytest.mark.parametrize(
    "doc,tag",
    [(b"<a/>", "a"), (b"<a />", "a"), (b"<ab/>", "ab"), (b"\xef\xbb\xbf<a/>", "a"), (b"<a/>\n", "a")],
)
def test_a_short_document_loads(doc: bytes, tag: str) -> None:
    with quiet():
        value = unwrap(_full(doc))
    assert value["document"]["tag"] == tag
    assert "xml_decl" not in value


@pytest.mark.parametrize("doc", [b"<?xm", b"<?xml", b"<?xml "])
def test_a_cut_declaration_asks_for_more_data(doc: bytes) -> None:
    with quiet():
        assert _attempt(_root(fixed_extraction(doc, "d.xml"))) == "EndOfDataException"


# ----- text outside the root element (TASK-86) -----


@pytest.mark.parametrize(
    "doc,where",
    [
        (b"junk<a></a>", "before"),
        (b"<!-- c --> junk<a/>", "before"),
        (b'<?xml version="1.0"?>\nx\n<a/>', "before"),
        (b"<a/>junk and more", "after"),
        (b"<a></a>junk and more", "after"),
        (b"<a/>x", "after"),
        (b"<a/>\n\x00\x00\x00", "after"),
        (b"<a/><!-- c -->junk", "after"),
        (b"<a/><?p q?> junk", "after"),
    ],
)
def test_text_outside_the_root_element_is_rejected(doc: bytes, where: str) -> None:
    """These never finished loading: two states handed back and forth without reading anything."""
    with quiet(), Trace(budget=500):  # a load that does not end fails here
        with pytest.raises(pparse.UnsupportedFormatException, match=f"text {where} the XML root element"):
            _full(doc)


def test_text_that_arrives_after_the_root_element_is_rejected_on_resume() -> None:
    doc = b"<a/>junk"
    with quiet(), Trace(budget=500):
        buf, extraction = growing_extraction(doc, 4, "d.xml")
        root = _root(extraction)
        assert _attempt(root) == "EndOfDataException"
        buf.seek(0, io.SEEK_END)
        buf.write(doc[4:])
        assert _attempt(root) == "UnsupportedFormatException"
