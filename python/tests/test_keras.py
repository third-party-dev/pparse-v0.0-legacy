"""Keras files against what h5py reads from them (the ``oracle.json`` of the current pparse's fixtures, read only), and
files that are made here if h5py and Keras are installed."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile

os.environ.setdefault("KERAS_BACKEND", "numpy")

from tests.test_formats import both
from tests.test_hdf5 import File, h5py, numpy
from tests.test_loaders import PYDIR, TARGET
from tests.test_truncation import FIXTURES, registry
from thirdparty.pparse import msg
from thirdparty.pparse.cbor import Span
from thirdparty.pparse.driver import Config, Driver
from thirdparty.pparse.scanner import ScanPolicy
from thirdparty.pparse.sources import SourceSet
from thirdparty.pparse.store import Store
from thirdparty.pparse.unipath import UnipathError

DATA = os.path.abspath(os.path.join(FIXTURES, "..", "..", "thirdparty_pparse", "tests", "data", "keras"))
READY = os.path.exists(os.path.join(TARGET, "release", "libpparse_plugin_keras.so"))
DTYPES = {"float32": "F32", "float16": "F16", "int8": "I8", "int32": "I32", "int64": "I64", "|V2": "BF16", "uint32": "U32"}


class Model(File):
    def __init__(self, path, config=Config()):
        super().__init__(path, config, part="ns+keras:/")
        self.info = self.value(self.root)
        kinds = {k: [n for n in self.store.children(self.root) if self.store.node(n).kind == k] for k in ("tensor", "config", "link", "shard")}
        self.tensors, self.configs, self.shards = kinds["tensor"], kinds["config"], kinds["shard"]

    def table(self):
        return [self.value(n) for n in self.tensors]

    def read(self, part):
        return b"".join(self.resolver.pieces(self.resolver.data(self.resolver.resolve(self.path, part))))

    def everything(self):
        return self.store.dump(), [self.bytes(n) for n in self.tensors + self.configs]


@unittest.skipUnless(READY, "needs the release plugins")
class Oracle(unittest.TestCase):
    maxDiff = 3000

    def model(self, name):
        if not os.path.isdir(DATA):
            self.skipTest("needs the data of the current pparse")
        return Model(os.path.join(DATA, name))

    def test_fixtures(self):
        """Every dataset is a tensor with the type, the shape and the bytes that h5py sees."""
        with open(os.path.join(DATA, "oracle.json")) as f:
            oracle = json.load(f)
        done = 0
        for name, want in oracle.items():
            if name.endswith(".json"):
                continue
            with self.subTest(name):
                m = self.model(name)
                have = {"/" + v["path"]: [v["dtype"], v["shape"], hashlib.sha256(m.bytes(n)).hexdigest()] for n, v in zip(m.tensors, m.table())}
                self.assertEqual(have, {k: [DTYPES[o["dtype"]], o["shape"], o["sha256"]] for k, o in want.items()})
                self.assertEqual((len(m.tensors), m.errors()), (len(want), []))
                done += 1
        self.assertEqual(done, 9)

    def test_names(self):
        seq = [["d1/0", "d1", "weight"], ["d1/1", "d1", "weight"], ["d2/0", "d2", "weight"], ["d2/1", "d2", "weight"]]
        for name in ("seq.keras", "seq.weights.h5"):
            rows = [[v["name"], v["layer"], v["role"]] for v in self.model(name).table()]
            self.assertEqual([r for r in rows if r[2] == "weight"], seq, name)
            # By number, not as text.
            self.assertEqual([r for r in rows if r[2] != "weight"], [["adam/%d" % i, "adam", "optimizer"] for i in range(len(rows) - 4)], name)
        m = self.model("seq-legacy.h5")
        self.assertEqual([[v["name"], v.get("layer"), v["role"]] for v in m.table()][:5],
                         [["seq/d1/kernel", "d1", "weight"], ["seq/d1/bias", "d1", "weight"], ["seq/d2/kernel", "d2", "weight"], ["seq/d2/bias", "d2", "weight"], ["adam/iteration", None, "optimizer"]])
        self.assertEqual({k: v for k, v in m.info.items()}, {"layout": "legacy", "keras_version": "3.16.0", "backend": "jax", "tensor_count": 14})
        self.assertEqual(self.model("func.keras").info, {"layout": "keras", "keras_version": "3.16.0", "date_saved": "2026-12-15@22:17:59", "tensor_count": 10})

    def test_configs(self):
        m = self.model("seq-legacy.h5")
        # The second is short, so it is a value of the attribute and not a span.
        have = [json.loads(m.bytes(n)) for n in m.configs]
        self.assertEqual([m.value(n)["name"] for n in m.configs], ["model_config", "training_config"])
        self.assertEqual((have[0]["config"]["name"], have[1]["loss"]), ("seq", "mse"))
        self.assertEqual(json.loads(m.read("ns+keras:/training_config")), have[1])
        k = self.model("seq.keras")
        with zipfile.ZipFile(k.path) as z:
            self.assertEqual(k.read("ns+keras:/config.json"), z.read("config.json"))


@unittest.skipUnless(READY, "needs the release plugins")
class Folder(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = d.name

    def path(self, name):
        return os.path.join(self.dir, name)

    def test_folder(self):
        """A model saved with ``zipped=False``: the same three files, beside each other."""
        whole = Model(os.path.join(FIXTURES, "seq.keras"))
        with zipfile.ZipFile(whole.path) as z:
            z.extractall(self.dir)
            config = z.read("config.json")
        m = Model(self.path("model.weights.h5"))
        self.assertEqual((m.table(), m.errors()), (whole.table(), []))
        self.assertEqual(m.read("ns+keras:/config.json"), config)
        both(self, ["ns+keras:/config.json"], [self.path("model.weights.h5")], whole=True)
        os.remove(self.path("config.json"))
        with self.assertRaisesRegex(UnipathError, "config.json"):
            m = Model(self.path("model.weights.h5"))
            m.read("ns+keras:/config.json")

    def test_weights_of_numpy(self):
        """What ``saving_lib.save_model(weights_format="npz")`` writes: dictionaries of arrays, pickled."""
        with zipfile.ZipFile(os.path.join(FIXTURES, "seq.keras")) as a, zipfile.ZipFile(self.path("a.keras"), "w") as b:
            for i in ("metadata.json", "config.json"):
                b.writestr(i, a.read(i))
            b.writestr("model.weights.npz", b"PK")
        m = Model(self.path("a.keras"))
        self.assertIn("pickled Python objects", str([e.message for _, e in m.store.errors(m.root)]))
        self.assertTrue(m.read("ns+keras:/config.json").startswith(b"{"))


@unittest.skipUnless(READY, "needs the release plugins")
class Paths(unittest.TestCase):
    CASES = (("seq.keras", "d2/0"), ("seq.keras", "model.weights.h5/ns+hdf5:/layers/dense/vars/1"), ("seq.keras", "nothing"), ("func.keras", "conv/0?id.path=layers/conv2d/vars/0"),
             ("seq-legacy.h5", "seq/d1/bias"), ("seq-legacy.h5", "training_config"), ("seq-legacy.h5", "model_weights/d1/seq/d1/bias"),
             ("shard.weights.json", "layers/dense/vars/1"), ("shard.weights.json", "layers/dense/vars?id.link=external"), ("shard.weights.json", "layers/nothing/vars/1"))

    def test_by_path(self):
        shard = Model(os.path.join(FIXTURES, "shard.weights.json"))
        self.assertEqual(shard.info, {"layout": "index", "group_count": 2, "shard_count": 1})
        self.assertEqual([shard.value(n) for n in shard.shards], [{"name": "shard_00000.weights.h5", "groups": 2}])
        whole = Model(os.path.join(FIXTURES, "shard_00000.weights.h5"))
        for v, n in zip(whole.table(), whole.tensors):
            self.assertEqual(shard.read("ns+keras:/" + v["path"]), whole.bytes(n))
            self.assertEqual(whole.read("ns+keras:/" + v["name"]), whole.bytes(n))
        with self.assertRaisesRegex(UnipathError, "nothing is named"):
            shard.read("ns+keras:/layers/nothing/vars/0")

    def test_cut_index(self):
        """An index is only read when its JSON is whole."""
        with open(os.path.join(FIXTURES, "shard.weights.json"), "rb") as f:
            whole = f.read()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.weights.json")
            for n in range(1, len(whole.rstrip())):
                with open(path, "wb") as f:
                    f.write(whole[:n])
                store = Store()
                sources = SourceSet()
                driver = Driver(store, registry().plugin_set()[0], sources, ScanPolicy(), Config())
                sid = sources.add_file(store, path)
                root = driver.add_root("keras", None, None, Span(sid, 0, n))
                driver.load_all(root)
                v = store.node(root)
                self.assertTrue(v.truncated or v.failed, n)
                self.assertFalse([c for c in store.children(root) if store.kind_of(c) in ("link", "shard")], n)

    def test_both_hosts(self):
        rust = os.path.join(TARGET, "release", "pparse")
        if not os.path.exists(rust):
            self.skipTest("needs the release host")
        registry()
        from tests.test_truncation import _REG

        good = 0
        for file, part in self.CASES:
            for more in ([], ["--bytes"]):
                runs = [subprocess.run([*cmd, "get", os.path.join(FIXTURES, file), "ns+keras:/" + part, "--plugins", _REG["d"], *more], capture_output=True, env=dict(os.environ, PYTHONPATH=PYDIR))
                        for cmd in ([rust], [sys.executable, "-m", "thirdparty.pparse"])]
                self.assertEqual(*[(r.returncode, r.stdout, r.stderr) for r in runs], (part, more))
                good += runs[0].returncode == 0
        self.assertEqual(good, 13)

    def test_every_mode(self):
        for name in ("func.keras", "seq-legacy.h5", "bf16.keras", "shard.weights.json"):
            path = os.path.join(FIXTURES, name)
            want = Model(path).everything()
            # The zip parser wants to see the end of the archive in one piece.
            small = 70000 if name.endswith(".keras") else 700
            for config in (Config(budget=msg.Budget(1, 1 << 20, 1 << 24), reuse_contexts=False), Config(budget=msg.Budget(1 << 30, 1 << 20, small)), Config(budget=msg.Budget(5, 1 << 20, 6 * small), reuse_contexts=False)):
                self.assertEqual(Model(path, config).everything(), want, name)


@unittest.skipUnless(READY and h5py, "needs the release plugins and h5py")
class Made(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = d.name

    def path(self, name):
        return os.path.join(self.dir, name)

    def test_archive_that_was_compressed(self):
        source = os.path.join(FIXTURES, "func.keras")
        with zipfile.ZipFile(source) as a, zipfile.ZipFile(self.path("a.keras"), "w", zipfile.ZIP_DEFLATED) as b:
            for i in a.namelist():
                b.writestr(i, a.read(i))
        a, b = Model(source), Model(self.path("a.keras"))
        self.assertEqual((b.table(), b.errors()), (a.table(), []))
        self.assertEqual([b.bytes(n) for n in b.tensors], [a.bytes(n) for n in a.tensors])

    def test_attributes_in_pieces(self):
        """Keras cuts what is over 64512 bytes; the last piece can be short."""
        config = json.dumps({"class_name": "Sequential", "config": {"name": "x" * 64512 * 2}}).encode()
        layers = [b"layer_%06d" % i for i in range(9000)]
        for tail in (0, 100, 3000):
            text = config + b" " * (64512 * 3 - len(config) + tail)
            with h5py.File(self.path("a.h5"), "w") as f:
                f.attrs["keras_version"] = b"2.5.0"
                for i in range(0, len(text), 64512):
                    f.attrs["model_config%d" % (i // 64512)] = text[i:i + 64512]
                g = f.create_group("model_weights")
                for i in range(3):
                    g.attrs["layer_names%d" % i] = layers[i * 3000:(i + 1) * 3000]
                for name in (layers[0], layers[8999]):
                    g.create_group(name).attrs["weight_names"] = [name + b"/kernel:0"]
                    g[name][name + b"/kernel:0"] = numpy.arange(6, dtype="f4").reshape(2, 3)
            for c in (Config(), Config(budget=msg.Budget(1, 1 << 20, 30000), reuse_contexts=False)):
                m = Model(self.path("a.h5"), c)
                self.assertEqual(m.bytes(m.configs[0]), text)
                self.assertEqual([v["name"] for v in m.table()], ["layer_000000/kernel:0", "layer_008999/kernel:0"])
                self.assertEqual(m.errors(), [])

    def test_unusual(self):
        """Weights that are chunked, linked, not there, or that nothing names."""
        with h5py.File(self.path("a.h5"), "w") as f:
            f.attrs["layer_names"] = [b"a", b"b"]
            a, b = f.create_group("a"), f.create_group("b")
            a.attrs["weight_names"], b.attrs["weight_names"] = [b"a/k", b"a/lost", b"a/g"], [b"b/shared"]
            a.create_dataset("a/k", data=numpy.arange(100, dtype="i4"), chunks=(7,), compression="gzip")
            a.create_group("a/g")
            f["b/b/shared"] = h5py.SoftLink("/a/a/k")
            f["other"] = numpy.zeros(3, "u1")
        m = Model(self.path("a.h5"))
        self.assertEqual([v["name"] for v in m.table()], ["a/k", "a/lost", "a/g", "b/shared", "other"])
        want = numpy.arange(100, dtype="i4").tobytes()
        self.assertEqual([m.bytes(n) for n in m.tensors], [want, b"", b"", want, bytes(3)])
        self.assertEqual([e[2] for e in m.errors()], ["the file has no dataset for this name", "this is not a dataset, or one that could not be read"])
        self.assertEqual(m.table()[3]["path"], "a/a/k")

    def test_many(self):
        """More than a page of objects and a batch of tensors, with one name twice."""
        with h5py.File(self.path("a.weights.h5"), "w") as f:
            f.create_group("vars")
            for i in range(300):
                g = f.create_group("layers/dense_%d/vars" % i)
                g.attrs["name"] = "d%d" % (i % 299)
                for k in range(12 if i == 7 else 2):
                    g[str(k)] = numpy.full(4, i * 20 + k, "f2")
        m = Model(self.path("a.weights.h5"))
        self.assertEqual((m.info["tensor_count"], m.errors()), (610, []))
        for n, v in zip(m.tensors, m.table()):
            _, layer, _, k = v["path"].split("/")
            self.assertEqual((v["name"], m.bytes(n)), ("d%d/%s" % (int(layer[6:]) % 299, k), numpy.full(4, int(layer[6:]) * 20 + int(k), "f2").tobytes()))
        self.assertEqual([v["name"] for v in m.table() if v["layer"] == "d7"], ["d7/%d" % i for i in range(12)])
        self.assertEqual(m.read("ns+keras:/d0/1?id.path=layers/dense_0/vars/1"), numpy.full(4, 1, "f2").tobytes())
        self.assertEqual(m.everything(), Model(self.path("a.weights.h5"), Config(budget=msg.Budget(1, 1 << 20, 1 << 24), reuse_contexts=False)).everything())

    def test_written_by_keras(self):
        """Models of several kinds, saved in each way: the tensors are the model's variables."""
        try:
            import keras
        except Exception as e:  # its backends raise what they like
            self.skipTest("needs keras: %s" % e)
        L = keras.layers
        inner = keras.Sequential([keras.Input((8,)), L.Dense(8, name="same"), L.BatchNormalization()], name="inner")
        x = keras.Input((6, 5))
        y = L.Bidirectional(L.LSTM(4, name="cell"))(x)
        y = L.Dense(3, name="same")(inner(y))
        models = {"nested": keras.Model(x, y), "plain": keras.Sequential([keras.Input((4, 6)), L.Conv1D(3, 2), L.GroupNormalization(3), L.Flatten(), L.Dense(2, dtype="float16")])}
        for name, model in models.items():
            want = sorted((list(v.shape), DTYPES[str(v.dtype)], numpy.asarray(v).tobytes()) for v in model.weights)
            for end in (".keras", ".weights.h5", ".h5"):
                path = self.path(name + end)
                (model.save_weights if end == ".weights.h5" else model.save)(path)
                m = Model(path)
                have = sorted((v["shape"], v["dtype"], m.bytes(n)) for n, v in zip(m.tensors, m.table()) if v["role"] == "weight")
                self.assertEqual((have, m.errors()), (want, []), (name, end))
                self.assertEqual(m.info["layout"], {".keras": "keras", ".h5": "legacy"}.get(end, "weights"))
        big = keras.Sequential([keras.Input((64,)), L.Dense(64), L.Dense(64), L.Dense(64)])
        big.save_weights(self.path("big.weights.json"), max_shard_size=2e-5)
        m = Model(self.path("big.weights.json"))
        self.assertGreater(len(m.shards), 1)
        have = [m.read("ns+keras:/layers/dense%s/vars/%d" % (s, i)) for s in ("", "_1", "_2") for i in (0, 1)]
        self.assertEqual(have, [numpy.asarray(v).tobytes() for v in big.weights])


if __name__ == "__main__":
    unittest.main()
