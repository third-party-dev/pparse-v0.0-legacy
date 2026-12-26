"""The pytorch plugin (zip child + pickle child) on the torch.save fixtures.

Oracle 1: the pickle is unpickled here with stub classes (the way torch's own loader works: persistent ids,
`_rebuild_tensor_v2/_v3`, module state with `_parameters`), which gives every tensor's name, dtype, size,
stride, storage offset and storage key; the plugin's `tensor` nodes must say the same and their spans must be
the bytes of the storage (checked against Python's zipfile member offsets).
Oracle 2: the current pparse (read only, own process) on the fixtures it can read: tensor names and dtypes.
"""

import collections
import json
import os
import pickle
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile

from tests.test_loaders import TARGET
from tests.test_truncation import FIXTURES, registry
from tests.test_two_host import rust_binary
from thirdparty.pparse import cbor
from thirdparty.pparse.driver import Config, Driver
from thirdparty.pparse.handle import Missing, NodeHandle
from thirdparty.pparse.scanner import ScanPolicy
from thirdparty.pparse.sources import SourceSet
from thirdparty.pparse.store import Store

OLD = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "thirdparty_pparse", "src"))
FILES = ["torch.pt", "torch-sd.pt", "torch-ckpt.pt", "torch-module.pt", "torch-v3.pt"]
OLD_DTYPES = {"float32": "F32", "float16": "F16", "int64": "I64", "bool": "BOOL"}
SIZES = {"FloatStorage": ("float32", 4), "HalfStorage": ("float16", 2), "LongStorage": ("int64", 8), "BoolStorage": ("bool", 1)}
V3 = {"float8_e4m3fn": 1, "uint16": 2, "float32": 4}


class Stub:
    """Stands for any global of the pickle: calling it records the call."""

    def __init__(self, module, name):
        self.module, self.name = module, name

    def __call__(self, *args):
        return Call(self, args)

    def __repr__(self):
        return "%s.%s" % (self.module, self.name)


class Call:
    def __init__(self, f, args):
        self.f, self.args, self.state = f, args, None

    def __setstate__(self, s):
        self.state = s

    def __setitem__(self, k, v):
        self.items = getattr(self, "items", collections.OrderedDict())
        self.items[k] = v


class Storage:
    def __init__(self, cls, key, numel):
        self.cls, self.key, self.numel = cls, key, numel


class Obj:
    def __setstate__(self, s):
        self.state = s


class Loader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if name.endswith("Storage") or module == "torch" and name in V3:
            return name
        if module.startswith("torch.nn"):
            return type(name, (Obj,), {})
        return Stub(module, name)

    def persistent_load(self, pid):
        kind, cls, key, _loc, numel = pid[:5]
        assert kind == "storage"
        return Storage(cls, key, numel)


def expected(path):
    """{name: (dtype, size, stride, offset, key)} by unpickling with stubs."""
    z = zipfile.ZipFile(path)
    pkl = [n for n in z.namelist() if n.endswith("data.pkl")][0]
    prefix = pkl[: -len("data.pkl")]
    obj = Loader(__import__("io").BytesIO(z.read(pkl))).load()
    out = {}

    def tensor(c):
        f = c.f.name
        s, off, size, stride = c.args[:4]
        if f == "_rebuild_tensor_v3":
            dtype = c.args[6]
        else:
            dtype = SIZES[s.cls][0]
        return (dtype, list(size), list(stride), off, s.key)

    def walk(o, path):
        if isinstance(o, Call) and o.f.name.startswith("_rebuild_tensor"):
            out[path] = tensor(o)
        elif isinstance(o, Call) and o.f.name == "_rebuild_parameter":
            walk(o.args[0], path)
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(v, k if k in ("_parameters", "_buffers", "_modules") and False else (path + "." + str(k) if path else str(k)))
        elif isinstance(o, Obj):
            walk(o.state, path)

    def walk2(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("_parameters", "_buffers", "_modules"):
                    walk2(v, path)
                else:
                    walk2(v, path + "." + str(k) if path else str(k))
        elif isinstance(o, Call) and o.f.name.startswith("_rebuild_tensor"):
            out[path] = tensor(o)
        elif isinstance(o, Call) and o.f.name == "_rebuild_parameter":
            walk2(o.args[0], path)
        elif isinstance(o, Obj):
            walk2(o.state, path)
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                walk2(v, path + "." + str(i) if path else str(i))

    walk2(obj, "")
    members = {i.filename: i for i in z.infolist()}
    infos = {}
    with open(path, "rb") as f:
        data = f.read()
    for name, (dtype, size, stride, off, key) in out.items():
        zi = members[prefix + "data/" + key]
        # the data starts after the local header
        n, m = int.from_bytes(data[zi.header_offset + 26 : zi.header_offset + 28], "little"), int.from_bytes(data[zi.header_offset + 28 : zi.header_offset + 30], "little")
        start = zi.header_offset + 30 + n + m
        item = SIZES_BY_DTYPE.get(dtype) or V3[dtype]
        ext = 0 if 0 in size else 1 + sum((d - 1) * s for d, s in zip(size, stride)) if size else 1
        infos[name] = (dtype, size, stride, off, key, start + off * item, ext * item)
    return infos


SIZES_BY_DTYPE = {v[0]: v[1] for v in SIZES.values()}


def parse(path):
    reg = registry()
    plugins, failed = reg.plugin_set()
    assert not failed, failed
    scanner = reg.scanner()
    store, sources = Store(), SourceSet()
    sid = sources.add_file(store, path)
    driver = Driver(store, plugins, sources, ScanPolicy(), Config())
    root, state = scanner.open(driver, scanner.match_for("pytorch"), cbor.Span(sid, 0, sources.length(sid)), lambda _: None)
    parse.driver = driver
    return store, root, state


def tensors(store, root):
    out = {}
    for c in store.children(root):
        v = store.node(c)
        if v.kind == "tensor":
            d = dict(v.value.pairs)
            out[d["name"]] = (d, v.span, store.errors(c))
    return out


OLD_SCRIPT = """
import json, sys
from thirdparty.pparse.view.pytorch import PyTorch
v = PyTorch().open_fpath(sys.argv[1])
print(json.dumps({n: [v.tensor(n).get_type(), list(v.tensor(n).get_shape())] for n in v.tensor_names()}))
"""


def old(path):
    if not os.path.isdir(OLD):
        return None
    try:
        r = subprocess.run([sys.executable, "-P", "-c", OLD_SCRIPT, path], capture_output=True, env=dict(os.environ, PYTHONPATH=OLD), timeout=120, cwd=os.path.dirname(path))
    except (OSError, subprocess.TimeoutExpired):
        return None
    return json.loads(r.stdout) if r.returncode == 0 else None


@unittest.skipUnless(os.path.exists(os.path.join(TARGET, "release", "libpparse_plugin_pytorch.so")), "needs the release plugins")
class PytorchTests(unittest.TestCase):
    def test_tensors_match_the_unpickled_object(self):
        for name in FILES:
            path = os.path.join(FIXTURES, name)
            with self.subTest(name):
                want = expected(path)
                self.assertTrue(want)
                store, root, state = parse(path)
                self.assertEqual(state, "done")
                got = tensors(store, root)
                self.assertEqual(list(got), list(want))
                for n, (dtype, size, stride, off, key, start, length) in want.items():
                    d, span, errors = got[n]
                    self.assertEqual((d["dtype"], d["shape"], d["stride"], d["storage_offset"], d["storage_key"]), (dtype, size, stride, off, key), n)
                    self.assertEqual((span.offset, span.length), (start, length), n)
                    self.assertEqual(errors, [], n)
                    self.assertEqual(span.source, 1)

    def test_names_and_dtypes_agree_with_the_old_pparse(self):
        for name in ["torch.pt", "torch-sd.pt"]:
            path = os.path.join(FIXTURES, name)
            o = old(path)
            if o is None:
                self.skipTest("the current pparse cannot read %s here" % name)
            store, root, _ = parse(path)
            got = tensors(store, root)
            with self.subTest(name):
                if not o:
                    continue  # the current parser finds no tensor in a bare `{name: tensor}` pickle with one entry
                self.assertEqual(sorted(got), sorted(o))
                for n, (dt, shape) in o.items():
                    self.assertEqual(OLD_DTYPES[got[n][0]["dtype"]], dt, n)
                    # the current parser reverses the size (FORMAT-pytorch.md: "likely bug"); the file says otherwise
                    self.assertEqual(sorted(shape), sorted(got[n][0]["shape"]), n)

    def test_root_value_and_children(self):
        store, root, _ = parse(os.path.join(FIXTURES, "torch.pt"))
        v = dict(store.node(root).value.pairs)
        self.assertEqual((v["archive"], v["tensor_count"]), ("torch/", 1))
        kinds = [store.node(c).kind for c in store.children(root)]
        self.assertEqual(kinds, ["array", "tensor"])  # the archive (the pickle is in its entry), the tensor

    def test_the_object_and_the_archive_are_reached_from_the_checkpoint(self):
        path = os.path.join(FIXTURES, "torch-ckpt.pt")
        store, root, _ = parse(path)
        archive = NodeHandle(parse.driver, store.children(root)[0])
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
        self.assertEqual([dict(e.pairs)["name"] for e in archive.values()], names)
        self.assertEqual([store.node(c).kind for c in store.children(root)[1:]], ["tensor"] * len(expected(path)))
        entry = next(i for i, n in enumerate(names) if n.endswith("/data.pkl"))
        with self.assertRaises(Missing):
            archive.content(entry + 1)  # raw data only
        want = expected(path)
        for name in want:
            # The dotted name leads to the call that makes the tensor (a key can have dots itself).
            at, rest = [entry], name
            while rest:
                key = next(k for k in archive.keys(*at) if rest == str(k) or rest.startswith(str(k) + "."))
                at.append(key)
                rest = rest[len(str(key)) + 1 :]
            self.assertEqual(archive.about(*at), "call")
            self.assertEqual(archive.value(*at, 1, 0, 0, 2), want[name][4])

    def test_a_compressed_pickle_is_read_like_a_stored_one(self):
        path = os.path.join(FIXTURES, "torch-sd.pt")
        with tempfile.TemporaryDirectory() as d:
            dst = os.path.join(d, "x.pt")
            with zipfile.ZipFile(path) as zi, zipfile.ZipFile(dst, "w") as zo:
                for n in zi.namelist():
                    zo.writestr(n, zi.read(n), zipfile.ZIP_DEFLATED if n.endswith("data.pkl") else zipfile.ZIP_STORED)
            store, root, state = parse(dst)
            self.assertEqual((state, list(tensors(store, root))), ("done", list(expected(path))))

    def test_a_broken_pickle_fails_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            for data, code in ((b"\x80\x04]q", "truncated"), (b"\x80\x04a.", "malformed")):
                dst = os.path.join(d, "x.pt")
                with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:
                    z.writestr("a/data.pkl", data)
                    z.writestr("a/data/0", bytes(16))
                store, root, state = parse(dst)
                self.assertEqual((state, [e[1].code for e in store.errors(root)]), ("failed", [code]))

    def test_a_checkpoint_with_many_tensors(self):
        """More members and more of an object than fit in one reply; the same store on both hosts."""
        n = 3000
        body = b"".join(
            pickle.BINUNICODE + struct.pack("<I", 18) + b"layers.%04d.weight" % i
            + b"ctorch._utils\n_rebuild_tensor_v2\n(("
            + b"X\x07\x00\x00\x00storagectorch\nFloatStorage\nX\x04\x00\x00\x00%04dX\x03\x00\x00\x00cpuK\x04tQ" % i
            + b"K\x00K\x02K\x02\x86K\x02K\x01\x86\x89}tR"
            for i in range(n)
        )
        with tempfile.TemporaryDirectory() as d:
            dst = os.path.join(d, "x.pt")
            with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:
                z.writestr("a/data.pkl", b"\x80\x02}(" + body + b"u.")
                for i in reversed(range(n)):
                    z.writestr("a/data/%04d" % i, bytes(16))
            store, root, state = parse(dst)
            self.assertEqual((state, store.errors(root)), ("done", []))
            rows = [dict(store.node(c).value.pairs) for c in store.children(root) if store.node(c).kind == "tensor"]
            self.assertEqual([(r["name"], r["storage_key"]) for r in rows], [("layers.%04d.weight" % i, "%04d" % i) for i in range(n)])
            rust = rust_binary()
            if rust is None:
                self.skipTest("the Rust host cannot be built here")
            plugins = os.path.join(TARGET, "release")
            for extra in ([], ["--budget", "1"], ["--fresh-contexts"]):
                r = subprocess.run([rust, "parse", dst, "--parser", "pytorch", "--plugins", plugins, "--dump", "bin"] + extra, capture_output=True)
                self.assertEqual(r.returncode, 0, r.stderr)
                got = Store.import_dump(r.stdout)
                self.assertEqual([got.node(c).value for c in got.children(root)], [store.node(c).value for c in store.children(root)], extra)

    def test_storages_are_not_read(self):
        """Neither by this parser nor by the zip parser it uses."""
        with tempfile.TemporaryDirectory() as d:
            dst = os.path.join(d, "x.pt")
            with zipfile.ZipFile(os.path.join(FIXTURES, "torch-sd.pt")) as zi, zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as zo:
                for i in zi.infolist():
                    data = zi.read(i)
                    zo.writestr(i, data + bytes(3 << 20) if "/data/" in i.filename else data)
            read = []
            real = SourceSet.read_up_to
            try:
                SourceSet.read_up_to = lambda s, r: read.append(r.length) or real(s, r)
                store, root, state = parse(dst)
            finally:
                SourceSet.read_up_to = real
            self.assertEqual((state, len(tensors(store, root))), ("done", len(expected(dst))))
            self.assertLess(sum(read), 1 << 20)

    def test_not_a_checkpoint(self):
        for name in ["stored.zip", "single.gz"]:
            store, root, state = parse(os.path.join(FIXTURES, name))
            self.assertEqual(state, "failed", name)
            self.assertTrue(store.errors(root), name)

    def test_a_missing_storage_member_is_an_error_on_the_tensor(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(FIXTURES, "torch-sd.pt")
            dst = os.path.join(d, "x.pt")
            with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as zo:
                for i in zi.infolist():
                    if i.filename.endswith("data/0"):
                        continue
                    zo.writestr(i, zi.read(i))
            store, root, state = parse(dst)
            got = tensors(store, root)
            self.assertEqual(state, "done")
            d0, span, errors = got["embed.weight"]
            self.assertIsNone(span)
            self.assertEqual([e[1].code for e in errors], ["malformed"])
            self.assertIsNotNone(got["layers.0.w"][1])


if __name__ == "__main__":
    unittest.main()
