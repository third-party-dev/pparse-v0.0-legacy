"""Record independent readelf results beside each locally built ELF sample."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path


def readelf(path: Path, *options: str) -> str:
    return subprocess.check_output(
        ["readelf", *options, str(path)],
        env={**os.environ, "LC_ALL": "C"},
        text=True,
    )


def integer(text: str, base: int = 10) -> int:
    return int(text.split()[0], base)


def make_oracle(path: Path) -> dict:
    report = readelf(path, "-hlSW", "--dyn-syms", "-sW", "-dW", "-nW")
    bits, phnum, shnum = (
        int(re.search(pattern, report)[1])
        for pattern in (
            r"Class:\s+ELF(\d+)",
            r"Number of program headers:\s+(\d+)",
            r"Number of section headers:\s+(\d+)",
        )
    )
    sections = []
    section_row = re.compile(r"\s*\[\s*\d+\]\s+(?:(\S+)\s+)??\S+\s+([\da-f]+)\s+([\da-f]+)\s+([\da-f]+)\s")
    for line in report.splitlines():
        match = section_row.match(line)
        if match:
            name, *values = match.groups()
            sections.append([name or "", *(int(value, 16) for value in values)])
    segments = []
    for line in report.splitlines():
        fields = line.split()
        if len(fields) >= 7 and all(value.startswith("0x") for value in fields[1:6]):
            segments.append([int(fields[i], 16) for i in (1, 2, 4, 5)])

    symbols = {}
    table = None
    if not shnum:
        report += "\n" + readelf(path, "-D", "-sW")
    for line in report.splitlines():
        match = re.match(r"Symbol table '(\.dynsym|\.symtab)' contains", line)
        if match or line.startswith("Symbol table for image contains"):
            table = symbols.setdefault(match[1][1:] if match else "dynsym", [])
        elif table is not None and re.match(r"\s*\d+:\s+\w+", line):
            index, value, size, kind, bind, visibility, ndx, *name = line.split()
            table.append(
                [int(index[:-1]), int(value, 16), integer(size, 0), kind, bind, visibility, " ".join(name), ndx]
            )

    metadata = {}
    build_id = re.search(r"Build ID: ([\da-f]+)", report)
    if build_id:
        metadata["build_id"] = build_id[1]
    interpreter = re.search(r"Requesting program interpreter: ([^\]]+)", report)
    if interpreter:
        metadata["interpreter"] = interpreter[1]
    tags = []
    for code, tag, text in re.findall(r"^\s*(0x[\da-f]+)\s+\((\w+)\)\s+(.+)$", report, re.MULTILINE):
        entry = {"tag": int(code, 16)}
        if tag in ("NEEDED", "SONAME", "RPATH", "RUNPATH"):
            string = text[text.index("[") + 1 : text.rindex("]")]
            entry["string"] = string
            if tag == "NEEDED":
                metadata.setdefault("needed", []).append(string)
            else:
                metadata[tag.lower()] = string
        elif re.fullmatch(r"(0x[\da-f]+|\d+(?: \(bytes\))?)", text.strip()):
            entry["value"] = integer(text, 0)
        tags.append(entry)
    if any(item[0] == ".comment" for item in sections):
        comments = readelf(path, "-p", ".comment")
        metadata["comment"] = re.findall(r"^\s*\[\s*[\da-f]+\]\s+(.*)$", comments, re.MULTILINE)
    notes = [
        [name, int(size, 16)] for name, size in re.findall(r"^\s*(GNU)\s+(0x[\da-f]+)\s+NT_", report, re.MULTILINE)
    ]
    assert len(sections) == shnum and len(segments) == phnum
    return {
        "header": [bits, phnum, shnum],
        "sections": sections,
        "segments": segments,
        "symbols": symbols,
        "metadata": metadata,
        "dynamic": tags,
        "notes": notes,
    }


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        path = Path(filename)
        oracle = path.with_suffix(path.suffix + ".oracle.json")
        oracle.write_text(json.dumps(make_oracle(path), indent=2) + "\n")
