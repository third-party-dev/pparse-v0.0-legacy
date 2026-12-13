"""Write the unit-test fixtures: small HDF5 files and ``oracle.json`` (what h5py reads from them).

Run with an interpreter that has h5py (oracle tool; pparse and its unit tests never import it):

    python tests/labs/hdf5/fixtures.py tests/data/hdf5
"""
import hashlib, json, os, sys
import numpy as np, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
# ``fixtures.py DIR --lab``: only write DIR/oracle.json, for every .h5 file in DIR (the lab samples).
LAB = "--lab" in sys.argv


def write(name, fill, **kw):
    """Write ``name``.h5 unless it is there already (a committed fixture is never rewritten: delete it to renew it)."""
    if os.path.exists(f"{out}/{name}.h5"):
        return
    with h5py.File(f"{out}/{name}.h5", "w", **kw) as f:
        fill(f)


def plain(v):
    """A JSON value for an attribute as the parser should decode it."""
    if isinstance(v, h5py.Empty): return None
    if isinstance(v, np.ndarray): return [plain(x) for x in v] if v.ndim else plain(v[()])
    if isinstance(v, (bytes, np.bytes_)): return bytes(v).decode("utf-8")
    if isinstance(v, (np.bool_, bool)): return int(v)
    if isinstance(v, np.integer): return int(v)
    if isinstance(v, np.floating): return float(v)
    if isinstance(v, str): return v
    raise TypeError(type(v))


def datatype(tid):
    cls = tid.get_class()
    d = {"class": int(cls), "size": tid.get_size()}
    if cls in (h5py.h5t.INTEGER, h5py.h5t.FLOAT): d["order"] = "<" if tid.get_order() == h5py.h5t.ORDER_LE else ">"
    if cls == h5py.h5t.INTEGER: d["signed"] = tid.get_sign() == h5py.h5t.SGN_2
    if cls == h5py.h5t.STRING: d["vlen"] = bool(tid.is_variable_str())
    return d


def describe(f, path, obj, seen):
    addr = h5py.h5o.get_info(obj.id).addr
    d = {"address": addr, "attrs": {k: plain(v) for k, v in obj.attrs.items()}}
    if isinstance(obj, h5py.Group):
        d["kind"] = "group"; d["links"] = {}
        for name in obj:
            link = obj.get(name, getlink=True)
            if isinstance(link, h5py.SoftLink): d["links"][name] = {"soft": link.path}
            elif isinstance(link, h5py.ExternalLink): d["links"][name] = {"external": [link.filename, link.path]}
            else: d["links"][name] = {"address": h5py.h5o.get_info(obj[name].id).addr}
        return d
    d["kind"] = "dataset"; d["shape"] = list(obj.shape); d["maxshape"] = list(obj.maxshape)
    d["dtype"] = datatype(obj.id.get_type())
    dcpl = obj.id.get_create_plist(); layout = dcpl.get_layout()
    d["layout"] = {h5py.h5d.COMPACT: "compact", h5py.h5d.CONTIGUOUS: "contiguous", h5py.h5d.CHUNKED: "chunked"}[layout]
    d["filters"] = [dcpl.get_filter(i)[0] for i in range(dcpl.get_nfilters())]
    if layout == h5py.h5d.CONTIGUOUS: d["offset"] = obj.id.get_offset()        # offset in the file (user block included)
    if layout == h5py.h5d.CHUNKED:
        d["chunk"] = list(obj.chunks); d["chunks"] = []
        for i in range(obj.id.get_num_chunks()):
            c = obj.id.get_chunk_info(i); d["chunks"].append([list(c.chunk_offset), c.filter_mask, c.byte_offset, c.size])
        d["chunks"].sort()
    t = obj.id.get_type().get_class()
    raw = None
    if t in (h5py.h5t.INTEGER, h5py.h5t.FLOAT, h5py.h5t.ENUM, h5py.h5t.COMPOUND) or (t == h5py.h5t.STRING and not obj.id.get_type().is_variable_str()):
        raw = np.asarray(obj[()]).tobytes()    # h5py keeps the file's byte order
    d["nbytes"] = None if raw is None else len(raw)
    d["sha256"] = None if raw is None else hashlib.sha256(raw).hexdigest()
    return d


def oracle(name):
    with h5py.File(f"{out}/{name}.h5", "r") as f:
        objs = {"/": describe(f, "/", f, None)}; seen = set()
        def visit(path, obj): objs["/" + path] = describe(f, path, obj, seen)
        f.visititems(visit)
        return {"size": os.path.getsize(f"{out}/{name}.h5"), "userblock": f.userblock_size, "objects": objs}


def compact(f):
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE); dcpl.set_layout(h5py.h5d.COMPACT)
    sp = h5py.h5s.create_simple((4,)); ds = h5py.h5d.create(f.id, b"c", h5py.h5t.STD_I32LE, sp, dcpl)
    ds.write(sp, sp, np.arange(4, dtype="<i4"))


def user(f): f["x"] = np.arange(3)
def extlink(f): f["x"] = np.arange(3); f["ext"] = h5py.ExternalLink("o.h5", "/x")

def new(f, paged=True):
    """New-style content (TASK-18.1.2). The root and every group but ``dense`` keep at most 8 links, so they stay compact."""
    f.attrs["backend"] = "tensorflow"; f.attrs["keras_version"] = np.bytes_("2.5.0"); f.attrs["nums"] = np.arange(3, dtype="<i8")
    g = f.create_group("g"); g.create_group("sub").create_dataset("kernel", data=np.arange(12, dtype="<f4").reshape(3, 4))
    c = f.create_group("chunks")
    c.create_dataset("single", data=np.arange(20, dtype="<i4").reshape(4, 5), chunks=(4, 5))
    c.create_dataset("single_gz", data=np.arange(600, dtype="<f4"), chunks=(600,), compression="gzip", shuffle=True, fletcher32=True)
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE); dcpl.set_chunk((4, 3)); dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
    sp = h5py.h5s.create_simple((10, 7)); d = h5py.h5d.create(c.id, b"implicit", h5py.h5t.STD_I16LE, sp, dcpl)
    d.write(sp, sp, np.arange(70, dtype="<i2").reshape(10, 7))
    c.create_dataset("fixed", data=np.arange(1000, dtype="<i4").reshape(10, 100), chunks=(4, 50))
    c.create_dataset("fixed_gz", data=np.arange(4000, dtype="<f4"), chunks=(1000,), compression="gzip", shuffle=True, fletcher32=True)
    if paged: c.create_dataset("paged", data=np.arange(1500, dtype="u1"), chunks=(1,))
    c.create_dataset("sparse", shape=(8,), dtype="<i2", chunks=(2,), fillvalue=7)[2:4] = [1, 2]
    c.create_dataset("grown", data=np.arange(10, dtype="<i4"), maxshape=(20,), chunks=(4,))
    i = f.create_group("idx")
    i.create_dataset("resizable", data=np.arange(6, dtype="u2"), maxshape=(None,), chunks=(4,))                  # extensible array
    i.create_dataset("btree2", data=np.arange(12, dtype="u2").reshape(3, 4), maxshape=(None, None), chunks=(2, 2))  # v2 B-tree
    k = f.create_group("links")
    k["soft"] = h5py.SoftLink("/chunks/fixed"); k["hard"] = c["fixed"]; k["ext"] = h5py.ExternalLink("o.h5", "/x")
    m = f.create_group("dense")
    for n in range(10): m.create_dataset(f"d{n}", data=np.int32(n))
    a = f.create_dataset("attrs", data=np.float32(1.5))
    for n in range(10): a.attrs[f"a{n}"] = n
    g.attrs["later"] = "x" * 200
    for n in range(6): g.attrs[f"a{n}"] = np.arange(8, dtype="<i8") + n        # the header grows: continuation blocks


def times(f):
    d = f.create_dataset("t", data=np.arange(3), track_times=True); d.attrs["a"] = 1


def paged(f): f["x"] = np.arange(3)


def dense(f):
    """Dense storage and the remaining chunk indexes (TASK-18.1.3), small."""
    f.attrs["backend"] = "tensorflow"
    t = f.create_dataset("target", data=np.arange(4, dtype="<i4"))
    m = f.create_group("many")
    for n in range(1200): m[f"l{n:04d}"] = t                                       # name tree of depth 2
    k = f.create_group("tracked", track_order=True)                                # creation-order trees (types 6 and 9)
    for n in range(12): k[f"s{n}"] = h5py.SoftLink(f"/many/l{n:04d}"); k.attrs[f"a{n}"] = np.arange(3, dtype="<i2") + n
    k["ext"] = h5py.ExternalLink("o.h5", "/x"); k["sub"] = f.create_group("g")
    a = f.create_dataset("attrs", data=np.float32(1.5))
    for n in range(40): a.attrs[f"a{n:02d}"] = n
    a.attrs["text"] = "x" * 300; a.attrs["fixed"] = np.bytes_("2.5.0"); a.attrs["names"] = np.array([b"dense", b"dense_1"])
    a.attrs["huge"] = np.arange(1100, dtype="<f4")                                 # past the heap's largest managed object
    i = f.create_group("idx")
    i.create_dataset("ea", data=np.arange(600, dtype="u1"), maxshape=(None,), chunks=(1,))          # data and super blocks
    i.create_dataset("ea_gz", data=np.arange(5000, dtype="<f4"), maxshape=(None,), chunks=(50,), compression="gzip", shuffle=True, fletcher32=True)
    i.create_dataset("ea_last", data=np.arange(30, dtype="<i2").reshape(3, 10), maxshape=(3, None), chunks=(1, 2))
    i.create_dataset("ea_sparse", shape=(40,), dtype="<i2", maxshape=(None,), chunks=(2,), fillvalue=7)[30:32] = [1, 2]
    i.create_dataset("bt2", data=np.arange(900, dtype="u1").reshape(30, 30), maxshape=(None, None), chunks=(2, 2))
    i.create_dataset("bt2_gz", data=np.arange(1600, dtype="<f4").reshape(40, 40), maxshape=(None, None), chunks=(10, 10), compression="gzip", shuffle=True, fletcher32=True)


if LAB:
    names = sorted(n[:-3] for n in os.listdir(out) if n.endswith(".h5"))
    json.dump({n + ".h5": oracle(n) for n in names}, open(f"{out}/oracle.json", "w"), sort_keys=True, separators=(",", ":"))
    for n in names: print(n, os.path.getsize(f"{out}/{n}.h5"))
    sys.exit()
write("earliest", lambda f: gen.build(f, 0, ext=False), libver="earliest")
write("earliest-many", lambda f: gen.build(f, 150, ext=False), libver="earliest")
write("compact", compact, libver="earliest")
write("userblock", user, userblock_size=512)
write("earliest-extlink", extlink, libver="earliest")
write("latest", lambda f: gen.build(f, 0, ext=True), libver="latest")
write("v110", lambda f: gen.build(f, 0, ext=True), libver=("v110", "v110"))
write("new-v18", lambda f: new(f, paged=False), libver=("v108", "v108"))
write("new-v110", new, libver=("v110", "v110"))
write("new-latest", new, libver="latest")
write("times", times, libver="latest", track_order=True)
write("paged", paged, libver="latest", fs_strategy="page", fs_persist=True)
write("dense-v110", dense, libver=("v110", "v110"))
write("dense-latest", dense, libver="latest")
names = ["dense-v110", "dense-latest", "earliest", "earliest-many", "compact", "userblock", "earliest-extlink", "latest", "v110", "new-v18", "new-v110", "new-latest", "times", "paged"]
json.dump({n + ".h5": oracle(n) for n in names}, open(f"{out}/oracle.json", "w"), sort_keys=True, separators=(",", ":"))
for n in names: print(n, os.path.getsize(f"{out}/{n}.h5"))
