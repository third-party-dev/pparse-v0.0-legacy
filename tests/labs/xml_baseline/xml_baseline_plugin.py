"""Pytest plugin: record digests of every XML document and dump the unit tests write (TASK-83).

Run (from the package root), before and after a change to lib/xmlio.py or dump.py:

    XML_BASELINE_OUT=/some/dir/manifest.json PYTHONPATH=tests/labs/xml_baseline \
        python3 -m pytest tests/unit -q -p xml_baseline_plugin

then compare two manifests with ``compare.py``. The manifest maps a test id to the SHA-256 of
each document it wrote through ``XmlWriter`` (in call order) and of all lines it sent through a
``Dumper``. Temporary-directory paths are replaced before hashing. ``_meta`` holds the deepest
XML indentation and the widest dump indentation seen in the run.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from typing import Any, Dict

import pytest

_TMP = re.compile(re.escape(tempfile.gettempdir()) + r"/(pytest-of-[^/\s\"<&]+/pytest-\d+|tmp[A-Za-z0-9_]+)")
_KEEP = os.environ.get("XML_BASELINE_KEEP")
_state: Dict[str, Any] = {"test": None, "manifest": {}, "xml_indent": 0, "xml_indent_test": "", "dump_indent": 0, "dump_indent_test": ""}


def _entry() -> Dict[str, Any]:
    return _state["manifest"].setdefault(_state["test"] or "<outside a test>", {"xml": [], "dump": None, "dump_lines": 0})


class _Tee:
    """Passes writes through and hashes them."""

    def __init__(self, out: Any) -> None:
        self._out = out
        self.sha = hashlib.sha256()
        self.size = 0

    def write(self, text: str) -> Any:
        clean = _TMP.sub("<TMP>", text)
        self.sha.update(clean.encode("utf-8", "surrogatepass"))
        if _KEEP:  # debugging aid: XML_BASELINE_KEEP=<file> appends every normalised document
            with open(_KEEP, "a", encoding="utf-8", errors="surrogatepass") as fobj:
                fobj.write(clean)
        self.size += len(text)
        if text.startswith("\n"):
            indent = len(text) - 1 - len(text[1:].lstrip(" "))
            if indent > _state["xml_indent"]:
                _state["xml_indent"], _state["xml_indent_test"] = indent, _state["test"]
        return self._out.write(text)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._out, name)


def pytest_configure(config: pytest.Config) -> None:
    import thirdparty.pparse.lib  # noqa: F401  (must come first: dump.py and lib import each other)
    from thirdparty.pparse import dump as dump_module
    from thirdparty.pparse.lib import xmlio

    writer_init = xmlio.XmlWriter.__init__
    write_document = xmlio.XmlWriter.write_document

    def init(self: Any, out: Any, *args: Any, **kwargs: Any) -> None:
        self._baseline_tee = _Tee(out)
        writer_init(self, self._baseline_tee, *args, **kwargs)

    def document(self: Any, root: Any) -> None:
        try:
            write_document(self, root)
        finally:
            tee = self._baseline_tee
            _entry()["xml"].append({"sha256": tee.sha.hexdigest(), "chars": tee.size, "fidelity": self.options.fidelity})

    xmlio.XmlWriter.__init__ = init  # type: ignore[method-assign]
    xmlio.XmlWriter.write_document = document  # type: ignore[method-assign]

    dumper_init = dump_module.Dumper.__init__

    def dumper(self: Any, *args: Any, **kwargs: Any) -> None:
        dumper_init(self, *args, **kwargs)
        inner = self.cb

        def cb(dst: Any = None, value: str = "") -> None:
            entry = _entry()
            sha = entry.setdefault("_sha", hashlib.sha256())
            text = str(value)
            sha.update(_TMP.sub("<TMP>", text).encode("utf-8", "surrogatepass") + b"\n")
            entry["dump_lines"] += 1
            indent = len(text) - len(text.lstrip(" "))
            if indent > _state["dump_indent"]:
                _state["dump_indent"], _state["dump_indent_test"] = indent, _state["test"]
            inner(dst, value)

        self.cb = cb

    dump_module.Dumper.__init__ = dumper  # type: ignore[method-assign]


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item: pytest.Item) -> Any:
    _state["test"] = item.nodeid
    yield
    _state["test"] = None


def pytest_sessionfinish(session: pytest.Session) -> None:
    out = os.environ.get("XML_BASELINE_OUT")
    if not out:
        return
    manifest = {}
    for test, entry in _state["manifest"].items():
        sha = entry.pop("_sha", None)
        entry["dump"] = sha.hexdigest() if sha is not None else None
        if entry["xml"] or entry["dump"]:
            manifest[test] = entry
    manifest["_meta"] = {k: _state[k] for k in ("xml_indent", "xml_indent_test", "dump_indent", "dump_indent_test")}
    with open(out, "w", encoding="utf-8") as fobj:
        json.dump(manifest, fobj, indent=1, sort_keys=True)
