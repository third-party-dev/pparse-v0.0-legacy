"""Only the tests of what you are working on.

    python3 tools/quick.py zip            builds the zip plugin (native, WASM) and runs its tests
    python3 tools/quick.py                the same for every plugin whose files changed since its tests passed last
    python3 tools/quick.py host           the tests of both hosts, after a change in pparse-core, -msg, -platform or in python/thirdparty
    python3 tools/quick.py --python       all Python tests, each in a process of its own (builds nothing)
    python3 tools/quick.py --python --fast    the same without the sweeps and the two-host runs

Everything is ``tools/test.sh --full``: run it when a batch of work is done, and after a change in pparse-sdk, which is in every plugin.
``PPARSE_CARGO`` is the command to use as cargo.
"""

import argparse
import glob
import json
import os
import re
import shlex
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RUST, PYTHON = os.path.join(ROOT, "rust"), os.path.join(ROOT, "python")
STAMPS = os.path.join(RUST, "target", "quick.json")
CARGO = shlex.split(os.environ.get("PPARSE_CARGO", "cargo"))

#: Tests of a plugin that do not have its name (test_NAME.py, test_NAME_*.py), and the names of its parsers.
MORE = {
    "mlnet": ["test_probe", "test_mlnet"],
    "catboost": ["test_probe", "test_catboost"],
    "xgboost": ["test_probe", "test_xgboost"],
    "lightgbm": ["test_probe", "test_lightgbm"],
    "imgdnn": ["test_probe", "test_imgdnn"],
    "vnnmodel": ["test_probe", "test_vnnmodel"],
    "snapml": ["test_probe", "test_snapml"],
    "cambricon": ["test_probe", "test_cambricon"],
    "tensorrt": ["test_probe", "test_tensorrt"],
    "om": ["test_probe", "test_chips"],
    "samsung_nnc": ["test_probe", "test_chips"],
    "qnn": ["test_probe", "test_chips"],
    "hef": ["test_probe", "test_chips"],
    "espdl": ["test_probe", "test_chips"],
    "kmodel": ["test_probe", "test_chips"],
    "rknn": ["test_probe", "test_chips"],
    "nd4j": ["test_probe", "test_exports"],
    "bigdl_weights": ["test_probe", "test_exports"],
    "nnb": ["test_probe", "test_exports"],
    "espresso": ["test_probe", "test_exports"],
    "tvm": ["test_probe", "test_exports"],
    "dot": ["test_probe", "test_exports"],
    "cuda_fatbin": ["test_probe", "test_binaries"],
    "macho": ["test_probe", "test_binaries"],
    "pe": ["test_probe", "test_binaries"],
    "elf": ["test_probe", "test_binaries"],
    "flexbuffers": ["test_probe", "test_trees"],
    "java": ["test_probe", "test_trees"],
    "ubjson": ["test_probe", "test_trees"],
    "bson": ["test_probe", "test_trees"],
    "nnef": ["test_probe"],
    "megengine": ["test_probe"],
    "cntk": ["test_probe"],
    "torch7": ["test_probe"],
    "barracuda": ["test_probe"],
    "darknet": ["test_probe"],
    "mxnet": ["test_probe"],
    "bytes": ["test_ncnn"],
    "dlc": ["test_probe"],
    "tengine": ["test_probe"],
    "tnn": ["test_probe"],
    "ncnn": ["test_probe"],
    "mil_blob": ["test_coreml", "test_probe"],
    "flatbuffers": ["test_tflite", "test_tflite_oracle", "test_flatbuffers_profiles", "test_circle", "test_probe"],
    "gzip": ["test_chain"],
    "latin1": ["test_paddle", "test_codecs.Codecs"],
    "ppmd": ["test_archives.SevenZip"],
    "mlir": ["test_mlir", "test_probe"],
    "paddle_lite": ["test_paddle", "test_probe"],
    "paddle_params": ["test_paddle", "test_probe"],
    "protobuf": ["test_protobuf_text", "test_probe", "test_tensorflow", "test_paddle"],
    "rar": ["test_archives.Rar"],
    "sevenzip": ["test_archives.SevenZip"],
    "stream": ["test_codecs.Files"],
    "tar": ["test_chain", "test_archive_oracle"],
    "tfrecord": ["test_probe"],
    "unrar": ["test_archives.Rar"],
    "xml": ["test_xml_files", "test_probe"],
    "zip": ["test_archive_oracle", "test_probe"],
}
PARSERS = {"json": ["acuity", "hailo-manifest", "hailo-hn", "qnn-net", "orbax", "espresso-shape", "espresso-net", "onednn", "tvm-cache", "tvm-graph", "transformers", "mlpackage"], "xml": ["openvino"], "flatbuffers": ["ennc", "megengine", "dlc", "mslite", "executorch", "tflite", "circle", "armnn", "kann", "mnn", "tosa", "tosa-v0", "jax-export"], "protobuf": ["snapml", "xmodel", "bigdl", "nnabla", "cntk", "uff", "mediapipe", "mindir", "coreml", "onnx", "paddle", "caffe", "caffe2", "tf-graph", "tf-meta-graph", "tf-saved-model"], "zip": ["npz"]}
#: A plugin whose codec library has another name.
LIBRARY = {"unrar": "rar"}
HOST = ["test_cbor", "test_msg", "test_store", "test_driver", "test_derive", "test_requests", "test_deref", "test_unipath", "test_scanner", "test_identify", "test_probe",
        "test_fixed", "test_conformance", "test_loaders", "test_live_rpc", "test_sources", "test_xml", "test_cli", "test_depth", "test_bundles", "test_xsd", "test_sdk", "test_index_replay"]
HOST_CRATES = ["pparse-cbor", "pparse-msg", "pparse-core", "pparse-platform", "pparse-host", "pparse-xml"]
SWEEPS = ("test_two_host", "test_truncation", "test_xml", "test_index_replay")


def plugins():
    return sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(RUST, "plugins", "*", "Cargo.toml")) if "example" not in p)


def crates(name):
    library = LIBRARY.get(name, name)
    return ["pparse-plugin-" + name] + (["pparse-" + library] if os.path.exists(os.path.join(RUST, "codecs", library, "Cargo.toml")) else [])


def newest(name):
    folders = [os.path.join(RUST, "plugins", name), os.path.join(RUST, "codecs", LIBRARY.get(name, name))]
    files = [os.path.join(d, f) for top in folders for d, _, fs in os.walk(top) for f in fs]
    return max(map(os.path.getmtime, files + glob.glob(os.path.join(PYTHON, "tests", "test_%s.py" % name))))


def stamps():
    try:
        with open(STAMPS) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def cargo(*args):
    r = subprocess.run([*CARGO, *args], cwd=RUST, capture_output=True, text=True)
    if r.returncode:
        print("cargo %s\n%s%s" % (" ".join(args), r.stdout[-6000:], r.stderr[-6000:]))
    return r.returncode == 0


def flags(names):
    return [x for n in names for x in ("-p", n)]


def tests_of(name):
    """What to run for a plugin, as names for unittest."""
    from tests import test_codecs, test_truncation, test_two_host

    modules = [os.path.basename(p)[:-3] for p in glob.glob(os.path.join(PYTHON, "tests", "test_%s.py" % name)) + glob.glob(os.path.join(PYTHON, "tests", "test_%s_*.py" % name))]
    modules = [m for m in modules if not (name == "safetensors" and "index" in m)]
    out = ["tests." + m for m in modules + MORE.get(name, [])]
    if name in test_codecs.CODECS:
        out.append("tests.test_codecs.Codecs")
    clean = lambda s: s.replace(".", "_").replace("-", "_")
    for c in test_truncation.CASES:
        if c[0] in [name, *PARSERS.get(name, [])]:
            out.append("tests.test_truncation.Truncation.test_%s_%s" % (c[0], clean(c[1])))
    for p in test_two_host.PAIRS:
        if p[0] == name:
            out.append("tests.test_two_host.TwoHosts.test_%s_%s" % (name, clean(os.path.basename(p[3]))))
    return out


def each_test(names):
    """The single tests; a class of tests whose setup is costly is not taken apart."""
    out = []

    def walk(suite):
        for t in suite:
            walk(t) if isinstance(t, unittest.TestSuite) else out.append(t.id())

    for n in names:
        walk(unittest.defaultTestLoader.loadTestsFromName(n))
    return list(dict.fromkeys(out))


def python(names, jobs, codecs=()):
    env = dict(os.environ, PYTHONPATH=PYTHON, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("PPARSE_PLUGINS", None)
    if codecs:
        env["PPARSE_TEST_CODECS"] = ",".join(codecs)

    def run(test):
        began = time.time()
        r = subprocess.run([sys.executable, "-m", "unittest", test], cwd=PYTHON, env=env, capture_output=True, text=True)
        return test, r.returncode, r.stderr, time.time() - began

    failed, skipped, slow, tests = 0, 0, [], each_test(names)
    with ThreadPoolExecutor(jobs) as pool:
        for test, code, err, took in pool.map(run, tests):
            slow.append((took, test))
            skipped += "skipped=" in err
            if code:
                failed += 1
                print("FAIL %s\n%s" % (test, err[-3000:]))
    print("%d Python tests, %d failed, %d skipped; the slowest: %s" % (len(tests), failed, skipped, ", ".join("%s %.0f s" % (t.split(".")[-1], s) for s, t in sorted(slow, reverse=True)[:3])))
    return not failed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*")
    p.add_argument("--python", action="store_true")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--jobs", type=int, default=max(2, (os.cpu_count() or 4) // 2))
    args = p.parse_args()
    sys.path.insert(0, PYTHON)
    os.chdir(PYTHON)
    began = time.time()
    if args.python:
        names = sorted(os.path.basename(f)[:-3] for f in glob.glob("tests/test_*.py"))
        return 0 if python(["tests." + n for n in names if not (args.fast and n in SWEEPS)], args.jobs) else 1

    known, old = plugins(), stamps()
    names = args.names or [n for n in known if newest(n) > old.get(n, 0)]
    if unknown := [n for n in names if n not in known + ["host"]]:
        return "there is no plugin %s; there are %s and host" % (", ".join(unknown), ", ".join(known))
    if not names:
        print("no plugin changed since its tests passed")
        return 0
    print("testing " + ", ".join(names))
    mine = [n for n in names if n != "host"]
    built = [c for n in mine for c in crates(n)]
    host = HOST_CRATES if "host" in names else []
    ok = cargo("build", "--offline", "-p", "pparse-host", *flags(built))
    # Some tests run the release build of the host.
    ok = ok and cargo("build", "--offline", "--release", "-p", "pparse-host", *flags(["pparse-plugin-" + n for n in mine]))
    if mine:
        ok = ok and cargo("build", "--offline", "--release", "--target", "wasm32v1-none", *flags(["pparse-plugin-" + n for n in mine]))
    if not ok:
        return 1
    print("built after %.0f s" % (time.time() - began))

    from tests import test_codecs

    codecs = [n for n in mine if n in test_codecs.CODECS]
    with ThreadPoolExecutor(3) as pool:
        rust = pool.submit(cargo, "test", "--offline", *flags(built + host), "--", "--skip", "every_prefix_of_every_fixture") if built + host else None
        fuzz = pool.submit(subprocess.run, [sys.executable, os.path.join(ROOT, "tools", "fuzz_codecs.py"), "--seconds", "5", "--jobs", "4", *codecs]) if codecs else None
        good = python([t for n in mine for t in tests_of(n)] + (["tests." + t for t in HOST] if "host" in names else []), args.jobs, codecs)
        if rust and not rust.result():
            good = False
        if fuzz and fuzz.result().returncode:
            good = False
    if good:
        with open(STAMPS, "w") as f:
            json.dump({**old, **{n: began for n in mine}}, f)
    print("%s after %.0f s" % ("passed" if good else "FAILED", time.time() - began))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
