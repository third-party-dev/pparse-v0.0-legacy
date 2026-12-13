#!/usr/bin/env python3
"""Regenerate the lz4 codec fixtures in tests/data/lz4 (TASK-102).

The frames are written by the reference ``lz4`` command line tool, run in an Alpine container
(``apk add lz4``; v1.9.4 when this was written), never by pparse. Inputs are generated here,
deterministically; only the frames and ``manifest.json`` (size and sha256 of each decoded
output) are committed. Needs docker and network access for the image and package.

Usage: python3 -I tests/labs/lz4/gen.py
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "lz4"
IMAGE = "alpine:3.20"

# fixture name -> (input name, lz4 options)
FRAMES = {
    "small.lz4": ("small", ""),
    "empty.lz4": ("empty", ""),
    "text-default.lz4": ("text", ""),
    "text-b4-independent.lz4": ("text", "-B4 -BI"),
    "text-b4-linked.lz4": ("text", "-B4 -BD"),
    "text-b4-blockcrc-size.lz4": ("text", "-B4 -BX --content-size"),
    "text-b4-nocrc.lz4": ("text", "-B4 --no-frame-crc"),
    "text-b5-blockcrc.lz4": ("text", "-B5 -BX"),  # lz4 1.9.4 sets independent blocks whenever -BX is given, even with -BD
    "text-hc-linked.lz4": ("text", "-9 -B4 -BD"),
    "rand-b4.lz4": ("rand", "-B4"),
    "zeros-b4.lz4": ("zeros", "-B4"),
    "small-legacy.lz4": ("small", "-l"),
}


def inputs() -> dict:
    r = random.Random(7)
    words = [b"tensor", b"weight", b"bias", b"layer", b"conv", b"relu", b"pool", b"\n", b" ", b"0.125", b"model"]
    para = b"".join(r.choice(words) for _ in range(800))
    text = bytearray()
    while len(text) < 150_000:  # repeated paragraphs with small changes: matches cross 64 KiB blocks
        text += para
        text += str(len(text)).encode()
    return {
        "small": b"hello lz4 hello lz4 hello lz4!\n",
        "empty": b"",
        "text": bytes(text),
        "rand": bytes(r.getrandbits(8) for _ in range(20_000)),
        "zeros": b"\0" * 300_000,
    }


def main() -> int:
    data = inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp, "in"), Path(tmp, "out")
        src.mkdir()
        dst.mkdir()
        for name, blob in data.items():
            (src / f"{name}.bin").write_bytes(blob)
        script = "apk add --no-cache lz4 >/dev/null && lz4 --version && cd /in && " + " && ".join(
            f"lz4 -q -c {opts} {inp}.bin > /out/{fixture}" for fixture, (inp, opts) in FRAMES.items()
        )
        subprocess.run(
            ["docker", "run", "--rm", "-v", f"{src}:/in:ro", "-v", f"{dst}:/out", IMAGE, "sh", "-c", script], check=True
        )
        manifest = {}
        for fixture, (inp, opts) in FRAMES.items():
            (OUT / fixture).write_bytes((dst / fixture).read_bytes())
            blob = data[inp]
            manifest[fixture] = {"options": opts, "size": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(FRAMES)} frames and manifest.json to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
