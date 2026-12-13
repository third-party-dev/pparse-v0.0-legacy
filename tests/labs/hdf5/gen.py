"""Generate small HDF5 samples with h5py (oracle tool; never imported by pparse)."""
import json, sys, numpy as np, h5py
def build(f, many=0, ext=True):
    """Fill ``f``; ``many`` > 0 adds a group of that many datasets, 40 attributes and a larger attribute."""
    f.attrs["backend"] = "tensorflow"                      # vlen utf8 string -> global heap
    f.attrs["keras_version"] = np.bytes_("2.5.0")          # fixed string
    f.attrs["model_config"] = json.dumps({"k": "x" * 300})
    f.attrs["layer_names"] = np.array([b"dense", b"dense_1"])
    f.attrs["nums"] = np.arange(3, dtype="<i8")
    g = f.create_group("model_weights/dense/dense")
    g.create_dataset("kernel:0", data=np.arange(12, dtype="<f4").reshape(3, 4))        # contiguous
    g.create_dataset("bias:0", data=np.arange(4, dtype=">f8"))                         # big-endian
    f.create_dataset("chunked", data=np.arange(1000, dtype="<i4").reshape(10, 100), chunks=(4, 50))
    f.create_dataset("gz", data=np.arange(4000, dtype="<f4"), chunks=(1000,), compression="gzip", shuffle=True, fletcher32=True)
    f.create_dataset("scalar", data=np.float32(1.5))
    f.create_dataset("empty", shape=(0, 3), dtype="u1")
    f.create_dataset("unalloc", shape=(5,), dtype="i2")                                # no data written
    f.create_dataset("strs", data=np.array(["a", "bb"], dtype=object), dtype=h5py.string_dtype())
    f.create_dataset("fixedstr", data=np.array([b"ab", b"cde"]))
    f.create_dataset("f16", data=np.arange(3, dtype="<f2"))
    f.create_dataset("bools", data=np.array([True, False]))                             # enum
    f.create_dataset("cplx", data=np.array([1 + 2j], dtype="<c8"))                      # compound
    f.create_dataset("resizable", data=np.arange(6, dtype="u2"), maxshape=(None,), chunks=(4,))
    d = f.create_dataset("ref", (1,), dtype=h5py.ref_dtype); d[0] = g.ref
    f["soft"] = h5py.SoftLink("/chunked"); f["hard"] = f["chunked"]
    if ext: f["ext"] = h5py.ExternalLink("o.h5", "/x")
    f["scalar"].attrs["big"] = np.arange(20000 if f.libver[0] != "earliest" else 2000, dtype="<f4") if many else np.arange(4, dtype="<f4")
    if many:
        m = f.create_group("many")
        for i in range(many): m.create_dataset(f"d{i:04d}", data=np.int32(i))
        for i in range(40): m.attrs[f"a{i:03d}"] = i
def write_all(out):
    for name, kw in {"earliest": dict(libver="earliest"), "v110": dict(libver=("v110", "v110")), "latest": dict(libver="latest")}.items():
        for many in (0, 300):
            try:
                with h5py.File(f"{out}/{name}{'-many' if many else ''}.h5", "w", **kw) as f: build(f, many, ext=name != "earliest")
            except Exception as e: print(name, many, "FAILED", e)
    with h5py.File(f"{out}/compact.h5", "w", libver="earliest") as f:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE); dcpl.set_layout(h5py.h5d.COMPACT)
        sp = h5py.h5s.create_simple((4,)); ds = h5py.h5d.create(f.id, b"c", h5py.h5t.STD_I32LE, sp, dcpl)
        ds.write(sp, sp, np.arange(4, dtype="<i4"))
    with h5py.File(f"{out}/userblock.h5", "w", userblock_size=512) as f: f["x"] = np.arange(3)
    with h5py.File(f"{out}/paged.h5", "w", libver="latest", fs_strategy="page", fs_persist=True) as f: f["x"] = np.arange(3)
    with h5py.File(f"{out}/tracked.h5", "w", libver="latest", track_order=True) as f:
        g = f.create_group("g", track_order=True)
        for i in range(20): g[f"n{i}"] = i
    with h5py.File(f"{out}/earliest-extlink.h5", "w", libver="earliest") as f:
        f["x"] = np.arange(3); f["ext"] = h5py.ExternalLink("o.h5", "/x")

def deep(f):
    """Dense storage past one level (TASK-18.1.3): a depth 2 name tree, nested indirect heap blocks, huge heap objects."""
    g = f.create_group("links")
    for i in range(3000): g[f"{i:05d}" + "n" * 200] = h5py.SoftLink(f"/t/{i}")      # 630 KB of link messages
    d = f.create_dataset("attrs", data=np.float32(1.5))
    for i in range(800): d.attrs[f"a{i:04d}"] = i                                    # attribute name tree of depth 2
    d.attrs["huge"] = np.arange(20000, dtype="<f4")                                  # 80 KB: a huge heap object
    d.attrs["big"] = np.arange(1100, dtype="<f4")
    t = f.create_group("tracked", track_order=True)                                  # creation-order trees (types 6, 9)
    for i in range(40): t[f"n{i}"] = h5py.SoftLink("/attrs"); t.attrs[f"a{i}"] = i
def earray(f):
    """Extensible array chunk indexes: data blocks, super blocks, pages (written sparsely), filtered, unlimited dimension last."""
    f.create_dataset("full", data=np.arange(3000, dtype="u1"), maxshape=(None,), chunks=(1,))
    s = f.create_dataset("sparse", shape=(140000,), dtype="u1", maxshape=(None,), chunks=(1,), fillvalue=9)
    s[5] = 1; s[131100] = 2; s[139000] = 3                                           # the last two are in paged data blocks
    f.create_dataset("gz", data=np.arange(20000, dtype="<f4"), maxshape=(None,), chunks=(50,), compression="gzip", shuffle=True)
    f.create_dataset("last", data=np.arange(300, dtype="<i2").reshape(3, 100), maxshape=(3, None), chunks=(1, 2))
def btree2(f):
    """Version 2 B-tree chunk indexes: depth 2, and filtered records."""
    f.create_dataset("plain", data=np.arange(10000, dtype="u1").reshape(100, 100), maxshape=(None, None), chunks=(1, 1))
    f.create_dataset("gz", data=np.arange(40000, dtype="<f4").reshape(200, 200), maxshape=(None, None), chunks=(10, 10), compression="gzip", fletcher32=True)
def write_phase3(out):
    for name, fill in {"deep": deep, "earray": earray, "btree2": btree2}.items():
        for lib, kw in {"v110": dict(libver=("v110", "v110")), "latest": dict(libver="latest")}.items():
            with h5py.File(f"{out}/{name}-{lib}.h5", "w", **kw) as f: fill(f)

if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "phase3": write_phase3(sys.argv[1]); sys.exit()
    write_all(sys.argv[1])
