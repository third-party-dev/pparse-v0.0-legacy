#!/usr/bin/env python3
"""Compiles the .fbs schemas under schemas/ into .bfbs with flatc and writes schema bundles
(spec/cddl/manifest.cddl) into packages/ppnxt/bundles/. Reproducible: same flatc, same bytes.

    python3 make_bundles.py [--check]     (--check fails if the committed bundles differ)

The flatc version is recorded in each bundle's ``version`` ("<revision>.flatc-<flatc version>").
Needs ``flatc`` on the PATH and the Python host (python/thirdparty/pparse) for the CBOR encoding.
"""
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "bundles")
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))

from thirdparty.pparse import msg  # noqa: E402

PLUGIN, PLUGIN_VERSION = "flatbuffers", "0.1.0"
REVISION = "1"

# bundle id -> [(profile name, schema dir, schema file, extensions, magic (offset, bytes))]
BUNDLES = {
    "tflite": [
        ("tflite", "tflite", "schema.fbs", [".tflite"], [(4, b"TFL3")]),
        ("tflite-metadata", "tflite_metadata", "metadata_schema.fbs", [], [(4, b"M001")]),
    ],
}


def flatc_version():
    out = subprocess.run(["flatc", "--version"], capture_output=True, text=True, check=True).stdout
    m = re.search(r"(\d+\.\d+\.\d+)", out)
    if not m:
        raise SystemExit("cannot read the flatc version from: %r" % out)
    return m.group(1)


def compile_schema(src, work):
    d = os.path.join(work, "x")
    os.makedirs(d, exist_ok=True)
    subprocess.run(["flatc", "-o", d, "--binary", "--schema", src], check=True, capture_output=True)
    (name,) = [f for f in os.listdir(d) if f.endswith(".bfbs")]
    with open(os.path.join(d, name), "rb") as f:
        data = f.read()
    shutil.rmtree(d)
    return data


def build(out_dir):
    ver = flatc_version()
    os.makedirs(out_dir, exist_ok=True)
    written = {}
    for bid, profiles in BUNDLES.items():
        files, plist = [], []
        with tempfile.TemporaryDirectory() as work:
            for name, sdir, sfile, exts, magic in profiles:
                data = compile_schema(os.path.join(HERE, "schemas", sdir, sfile), work)
                fname = name + ".bfbs"
                written[fname] = data
                files.append(msg.BundleFile(fname, "bfbs", hashlib.sha256(data).digest()))
                ident = msg.Identification(
                    extensions=exts, magic=magic, rank="structure", supersedes=[], load_policy=msg.Full(), claims=[], container=None
                )
                plist.append(msg.BundleProfile(name, fname, ident))
        bundle = msg.SchemaBundle(bid, "%s.flatc-%s" % (REVISION, ver), PLUGIN, PLUGIN_VERSION, plist, files)
        written[bid + ".pparse-bundle"] = msg.encode_bundle(bundle)
    for fname, data in written.items():
        with open(os.path.join(out_dir, fname), "wb") as f:
            f.write(data)
    return written


def main():
    if "--check" in sys.argv:
        with tempfile.TemporaryDirectory() as t:
            fresh = build(t)
        bad = []
        for fname, data in fresh.items():
            try:
                with open(os.path.join(OUT, fname), "rb") as f:
                    same = f.read() == data
            except OSError:
                same = False
            if not same:
                bad.append(fname)
        if bad:
            raise SystemExit("bundles differ from the committed ones: %s" % ", ".join(bad))
        print("bundles are up to date")
        return
    for fname in build(OUT):
        print("wrote", os.path.normpath(os.path.join(OUT, fname)))


if __name__ == "__main__":
    main()
