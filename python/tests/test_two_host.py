"""Two-host conformance and differential harness: every (plugin, fixture) pair is parsed by the Rust host
(the ``pparse`` binary) and the Python host (``python -m thirdparty.pparse``) for every plugin kind that is
available, in every mode, and all the binary store dumps must be equal byte for byte.

Modes: a budget of one substep against the default, fresh contexts against reused, and both together.
The dump is deterministic (spec/store-dump.md), so any difference is a bug in one host or a plugin.

Adding a plugin/fixture pair is one line in ``PAIRS``: the plugin's crate name (its built library is found
under rust/target), its Python plugin module, and a fixture path.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

from tests.test_loaders import HAVE_WASMTIME, PYDIR, TARGET

ROOT = os.path.abspath(os.path.join(PYDIR, ".."))
RUST = os.path.join(ROOT, "rust")
FIXTURES = os.path.join(ROOT, "fixtures")

# (plugin id, Rust crate library name, Python plugin module, fixture)
PAIRS = [
    ("conformance", "pparse_plugin_conformance", "thirdparty.pparse.examples.conformance", "conformance/all.lrec"),
    # The json plugin has no Python build: native and WASM only.
    ("json", "pparse_plugin_json", None, "mixed.json"),
    ("json", "pparse_plugin_json", None, "nested.json"),
    ("json", "pparse_plugin_json", None, "duplicates.json"),
    # safetensors asks for a json child, so the json plugin sits beside it.
    ("safetensors", "pparse_plugin_safetensors", None, "model.safetensors", [("json", "pparse_plugin_json")]),
    ("safetensors", "pparse_plugin_safetensors", None, "model-00001-of-00002.safetensors", [("json", "pparse_plugin_json")]),
    # gzip derives its data with the deflate codec; the tar inside weights.tar.gz needs tar, safetensors and json.
    ("gzip", "pparse_plugin_gzip", None, "single.gz", [("deflate", "pparse_plugin_deflate")]),
    ("gzip", "pparse_plugin_gzip", None, "multi.gz", [("deflate", "pparse_plugin_deflate")]),
    ("gzip", "pparse_plugin_gzip", None, "weights.tar.gz", [("deflate", "pparse_plugin_deflate"), ("tar", "pparse_plugin_tar"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("tar", "pparse_plugin_tar", None, "ustar.tar", [("gzip", "pparse_plugin_gzip"), ("deflate", "pparse_plugin_deflate"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("tar", "pparse_plugin_tar", None, "gnu.tar", [("gzip", "pparse_plugin_gzip"), ("deflate", "pparse_plugin_deflate"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("tar", "pparse_plugin_tar", None, "pax.tar", [("gzip", "pparse_plugin_gzip"), ("deflate", "pparse_plugin_deflate"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("tar", "pparse_plugin_tar", None, "weights.tar", [("gzip", "pparse_plugin_gzip"), ("deflate", "pparse_plugin_deflate"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("pickle", "pparse_plugin_pickle", None, "sample-p0.pkl"),
    ("pickle", "pparse_plugin_pickle", None, "sample-p2.pkl"),
    ("pickle", "pparse_plugin_pickle", None, "sample-p4.pkl"),
    ("pickle", "pparse_plugin_pickle", None, "sample-p5.pkl"),
    # zip: members are decoded with the deflate codec; recognised contents get thunks of the other parsers.
    ("zip", "pparse_plugin_zip", None, "stored.zip", [("deflate", "pparse_plugin_deflate"), ("gzip", "pparse_plugin_gzip"), ("tar", "pparse_plugin_tar"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("zip", "pparse_plugin_zip", None, "deflated.zip", [("deflate", "pparse_plugin_deflate"), ("gzip", "pparse_plugin_gzip"), ("tar", "pparse_plugin_tar"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("zip", "pparse_plugin_zip", None, "descriptor.zip", [("deflate", "pparse_plugin_deflate"), ("gzip", "pparse_plugin_gzip"), ("tar", "pparse_plugin_tar"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("zip", "pparse_plugin_zip", None, "zip64.zip", [("deflate", "pparse_plugin_deflate"), ("gzip", "pparse_plugin_gzip"), ("tar", "pparse_plugin_tar"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    ("zip", "pparse_plugin_zip", None, "sample.npz", [("deflate", "pparse_plugin_deflate"), ("gzip", "pparse_plugin_gzip"), ("tar", "pparse_plugin_tar"), ("safetensors", "pparse_plugin_safetensors"), ("json", "pparse_plugin_json")]),
    # pytorch: a zip child (members), a pickle child (the object), the tensors from both.
    ("pytorch", "pparse_plugin_pytorch", None, "torch.pt", [("zip", "pparse_plugin_zip"), ("pickle", "pparse_plugin_pickle"), ("deflate", "pparse_plugin_deflate")]),
    ("pytorch", "pparse_plugin_pytorch", None, "torch-legacy.pt", [("zip", "pparse_plugin_zip"), ("pickle", "pparse_plugin_pickle"), ("deflate", "pparse_plugin_deflate")]),
    ("pytorch", "pparse_plugin_pytorch", None, "torch-sd.pt", [("zip", "pparse_plugin_zip"), ("pickle", "pparse_plugin_pickle"), ("deflate", "pparse_plugin_deflate")]),
    ("pytorch", "pparse_plugin_pytorch", None, "torch-module.pt", [("zip", "pparse_plugin_zip"), ("pickle", "pparse_plugin_pickle"), ("deflate", "pparse_plugin_deflate")]),
    ("pytorch", "pparse_plugin_pytorch", None, "torch-v3.pt", [("zip", "pparse_plugin_zip"), ("pickle", "pparse_plugin_pickle"), ("deflate", "pparse_plugin_deflate")]),
    # The Python RPC plugin and its Rust port (native, wasm) must give the same store.
    ("safetensors_index", "pparse_plugin_safetensors_index", "thirdparty.pparse.examples.safetensors_index", "model.safetensors.index.json", [("json", "pparse_plugin_json")]),
    # flatbuffers: the tflite profile comes from bundles/ (copied beside the plugin); metadata.tflite nests a second schema.
    ("flatbuffers", "pparse_plugin_flatbuffers", None, "tiny.tflite"),
    ("flatbuffers", "pparse_plugin_flatbuffers", None, "metadata.tflite"),
]

MODES = {
    "default": [],
    "budget-1": ["--budget", "1"],
    "fresh": ["--fresh-contexts"],
    "budget-1-fresh": ["--budget", "1", "--fresh-contexts"],
    # The load order changes node ids, so each order is compared against its own first run (rule 42).
    "depth": ["--order", "depth"],
    "depth-budget-1": ["--order", "depth", "--budget", "1"],
}


def rust_binary():
    """The Rust host, built if needed; ``None`` when cargo cannot build it here."""
    exe = os.path.join(TARGET, "debug", "pparse")
    try:
        subprocess.run(["cargo", "build", "--offline", "-p", "pparse-host"], cwd=RUST, check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        return exe if os.path.exists(exe) else None
    return exe


def plugin_dirs(root, plugin, lib, module, extra=()):
    """{kind: directory} holding the plugin in each kind that is available."""
    out = {}
    if module is not None:
        d = os.path.join(root, plugin, "rpc")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, plugin + ".pparse-rpc"), "w") as f:
            f.write("exec %s\narg -m\narg %s\nenv PYTHONPATH=%s\n" % (sys.executable, module, os.path.abspath(PYDIR)))
        out["rpc"] = d
        # The RPC plugin's helpers (a json child, ...) are native plugins beside it.
        for pid, library in extra:
            for sub in ("release", "debug"):
                so = os.path.join(TARGET, sub, "lib%s.so" % library)
                if os.path.exists(so):
                    shutil.copy(so, os.path.join(d, pid + ".so"))
                    break
    for pid, library in [(plugin, lib)] + list(extra):
        for sub in ("release", "debug"):
            so = os.path.join(TARGET, sub, "lib%s.so" % library)
            if os.path.exists(so):
                d = os.path.join(root, plugin, "native")
                os.makedirs(d, exist_ok=True)
                shutil.copy(so, os.path.join(d, pid + ".so"))
                out["native"] = d
                break
        wasm = os.path.join(TARGET, "wasm32v1-none", "release", library + ".wasm")
        if os.path.exists(wasm):
            d = os.path.join(root, plugin, "wasm")
            os.makedirs(d, exist_ok=True)
            shutil.copy(wasm, os.path.join(d, pid + ".wasm"))
            out["wasm"] = d
    if plugin == "flatbuffers":
        # The plugin's profiles come from the schema bundles next to it.
        for d in out.values():
            for name in os.listdir(os.path.join(ROOT, "bundles")):
                shutil.copy(os.path.join(ROOT, "bundles", name), os.path.join(d, name))
    return out


def run_host(host, rust, fixture, plugins, extra):
    cmd = [rust] if host == "rust" else [sys.executable, "-m", "thirdparty.pparse"]
    env = dict(os.environ, PYTHONPATH=os.path.abspath(PYDIR))
    env.pop("PPARSE_PLUGINS", None)
    return subprocess.run(cmd + ["parse", fixture, "--plugins", plugins, "--dump", "bin"] + extra, capture_output=True, env=env)


class TwoHosts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rust = rust_binary()
        cls.tmp = tempfile.mkdtemp(prefix="pparse-two-host-")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def check_pair(self, plugin, lib, module, fixture, extra=()):
        if self.rust is None:
            self.skipTest("the Rust host cannot be built here")
        dirs = plugin_dirs(self.tmp, plugin, lib, module, extra)
        fixture = os.path.join(FIXTURES, fixture)
        runs = [
            (kind, host, mode, d, list(extra))
            for kind, d in dirs.items()
            for host in ("rust", "python")
            if not (host == "python" and kind == "wasm" and not HAVE_WASMTIME)  # needs wasmtime-py
            for mode, extra in MODES.items()
        ]
        reference = {}
        with ThreadPoolExecutor(4) as pool:
            results = pool.map(lambda r: run_host(r[1], self.rust, fixture, r[3], r[4]), runs)
            for (kind, host, mode, _, extra), r in zip(runs, results):
                with self.subTest(plugin=plugin, kind=kind, host=host, mode=mode):
                    self.assertEqual(r.returncode, 0, r.stderr.decode(errors="replace"))
                    self.assertGreater(len(r.stdout), 0)
                    group = "depth" if "depth" in extra else "breadth"
                    reference.setdefault(group, r.stdout)
                    self.assertEqual(r.stdout, reference[group], "the dump differs from the first run's")
        self.assertTrue(len(dirs) >= 2, "need at least two plugin kinds to compare")


def _add(plugin, lib, module, fixture, extra=()):
    def test(self):
        self.check_pair(plugin, lib, module, fixture, extra)

    setattr(TwoHosts, "test_%s_%s" % (plugin, os.path.basename(fixture).replace(".", "_").replace("-", "_")), test)


for _pair in PAIRS:
    _add(*_pair)

if __name__ == "__main__":
    unittest.main()
