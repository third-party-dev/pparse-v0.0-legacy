"""Timing of XML save/load and dump on generated documents (TASK-83). Run before and after a change:

    PYTHONPATH=src python3 tests/labs/xml_baseline/bench.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import time

import thirdparty.pparse.lib as pparse

MODULE = "thirdparty.pparse.lazy.json"


def parse(data: bytes):
    # A file, not a buffer: an in-memory extraction over 64 KiB cannot be exported.
    path = os.path.join(tempfile.mkdtemp(), "bench.json")
    with open(path, "wb") as fobj:
        fobj.write(data)
    source = pparse.FileData(path=path)
    extraction = pparse.BytesExtraction(name="bench.json", reader=pparse.Range(source.open(), source.length))
    root = pparse.default_registry().parser(MODULE)()(extraction, "json").new_result_root()
    root.load()
    return extraction, root


def best(fn, repeat: int = 3) -> float:
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


def main() -> None:
    wide = json.dumps([{"id": i, "name": f"n{i}", "tags": ["a", "b", i], "pos": {"x": i * 0.5, "y": None}} for i in range(20000)]).encode()
    nested = ("[" * 100 + "1" + "]" * 100).encode()  # the code before TASK-83 cannot save more
    for label, data in (("wide 20k records", wide), ("100 nested arrays", nested)):
        extraction, root = parse(data)
        for fidelity in ("index", "values", "resume"):
            text = pparse.save_xml_string(extraction, fidelity=fidelity)
            save = best(lambda: pparse.save_xml_string(extraction, fidelity=fidelity))
            raw = text.encode()
            load = best(lambda: pparse.load_xml(raw, verify="none"))
            print(f"{label:18} {fidelity:6} save {save:6.3f}s  load {load:6.3f}s  {len(raw):>10} bytes")
        # Nested nodes print through the default dumper (stdout), so capture stdout.
        out = io.StringIO()

        def dump() -> None:
            out.seek(0)
            out.truncate()
            with contextlib.redirect_stdout(out):
                root.dump()

        seconds = best(dump)
        print(f"{label:18} dump   {seconds:6.3f}s  {out.getvalue().count(chr(10))} lines")


if __name__ == "__main__":
    main()
