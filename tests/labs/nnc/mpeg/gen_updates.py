"""Chains of profile 1 incremental updates from nncodec2, with its own decode as the oracle.

``<case>_<n>.nnc`` is the n-th update of a chain: temporal context modelling (tca), history dependent
contexts (hdsp) or both. Same environment as gen_edition2.py.
"""
import sys,types,json,hashlib
import numpy as np
import nncodec
fw=types.ModuleType("nncodec.framework"); fw.__path__=[]
for n,a in (("tensorflow_model","is_tef_model"),("pytorch_model","is_pyt_model")):
    m=types.ModuleType("nncodec.framework."+n); setattr(m,a,lambda x:False); setattr(fw,n,m); sys.modules["nncodec.framework."+n]=m
u=types.ModuleType("nncodec.framework.use_case_init"); fw.use_case_init=u; sys.modules["nncodec.framework.use_case_init"]=u
sys.modules["nncodec.framework"]=fw; nncodec.framework=fw
from nncodec.nnc import compression as c
from nncodec.nnc_core.hdsp.hdsp_tool import HdspTool

r = np.random.RandomState(1)
shapes = {"a.weight": (24, 40), "a.bias": (40,), "b.weight": (8, 6, 3, 3)}
# Updates that change the same places again and again, so that both tools pay off.
where = {n: r.rand(*s) < 0.3 for n, s in shapes.items()}
last = {n: (r.randn(*s) * 0.02 * where[n]).astype(np.float32) for n, s in shapes.items()}
updates = []
for _ in range(3):
    last = {n: (0.9 * v + 0.004 * r.randn(*v.shape) * where[n]).astype(np.float32) for n, v in last.items()}
    updates.append(last)


def state():
    return {"parameters": {}, "put_node_depth": {}, "device_id": None, "parameter_id": {}}


for case, tca, hdsp in (("tca", True, False), ("hdsp", False, True), ("tca_hdsp", True, True)):
    bases = state(), state()
    tools = (HdspTool(True), HdspTool(True)) if hdsp else (None, None)
    for n, update in enumerate(updates, 1):
        path = f"/out/{case}_{n}.nnc"
        try:
            c.compress({k: v.copy() for k, v in update.items()}, bitstream_path=path, compress_differences=True,
                       tca=tca and n > 1, approx_param_base=bases[0], update_base_param=True, hdsp_tool=tools[0],
                       block_id_and_param_type=None, qp=-30, verbose=False)
            d = c.decompress(path, approx_param_base=bases[1], update_base_param=True, hdsp_tool=tools[1],
                             return_hls=True, verbose=False)
            d = d[0] if isinstance(d, tuple) else d
            d = d.get("parameters", d)
            json.dump({k: dict(dtype=str(v.dtype), shape=list(v.shape), sha256=hashlib.sha256(v.tobytes()).hexdigest())
                       for k, v in d.items()}, open(f"/out/{case}_{n}.oracle.json", "w"), indent=1)
            print("ok", case, n)
        except BaseException as e:
            import traceback
            print("FAIL", case, n, repr(e)[:200])
            traceback.print_exc(limit=-4)
